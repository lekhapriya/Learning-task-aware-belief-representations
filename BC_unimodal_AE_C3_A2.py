import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from torch.utils.data import WeightedRandomSampler
import random

# ==========================================
# 1. ENCODERS (Universe, Action) - No Scalar

class UniverseHead(nn.Module):
    """ Encodes 84x84 Image -> Feature Vector """
    # CHANGED: input_channels default to 1
    def __init__(self, input_channels=1, input_h=84, input_w=84):
        super(UniverseHead, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_h, input_w)
            x = self._forward_convs(dummy)
            self.flatten_dim = x.view(1, -1).size(1)
            
        print(f"Initialized UniverseHead: Flat Dim {self.flatten_dim}")

    def _forward_convs(self, x):
        x = F.elu(self.conv1(x))
        x = F.elu(self.conv2(x))
        x = F.elu(self.conv3(x))
        x = F.elu(self.conv4(x))
        return x
        
    def forward(self, x):
        x = self._forward_convs(x)
        x = x.view(x.size(0), -1) 
        return x

class ActionEncoder(nn.Module):
    """ 
    Encodes Discrete Action -> Feature Vector 
    Structure: Relu(BN(W_a*a + b_a))
    """
    def __init__(self, num_actions, embedding_dim=32):
        super(ActionEncoder, self).__init__()
        # W_a * a is effectively an Embedding lookup for discrete actions
        self.embedding = nn.Embedding(num_actions, embedding_dim)
        # BN expects (N, C) or (N, C, L). We will permute in forward.
        self.bn = nn.BatchNorm1d(embedding_dim)
        
    def forward(self, x):
        # x shape: (Batch, Seq_Len)
        out = self.embedding(x) # (Batch, Seq, Embed_Dim)
        
        # Reshape for BatchNorm: (Batch, Dim, Seq)
        out = out.permute(0, 2, 1) 
        out = self.bn(out)
        out = F.relu(out)
        
        # Return to (Batch, Seq, Dim)
        return out.permute(0, 2, 1)

# ==========================================
# 2. RECURRENT MODEL (POMDP) - Unimodal

class Decoder(nn.Module):
    """ Decodes Belief State (h_t) -> Image """
    # output_channels default to 1
    def __init__(self, input_dim, output_channels=1):
        super(Decoder, self).__init__()
        self.spatial_h = 14 
        self.spatial_w = 14 
        self.conv_channels = 32
        
        self.linear = nn.Linear(input_dim, self.conv_channels * self.spatial_h * self.spatial_w)
        
        self.deconv1 = nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=1)
        self.deconv3 = nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=1)
        # Final layer outputs 'output_channels' (1)
        self.deconv4 = nn.ConvTranspose2d(32, output_channels, 3, stride=2, padding=1, output_padding=1)
    
    def forward(self, x):
        x = F.relu(self.linear(x))
        x = x.view(-1, self.conv_channels, self.spatial_h, self.spatial_w)
        x = F.elu(self.deconv1(x))
        x = F.elu(self.deconv2(x))
        x = F.elu(self.deconv3(x))
        x = torch.sigmoid(self.deconv4(x)) 
        return x

class RecurrentICM(nn.Module):
    # input_channels default to 1
    def __init__(self, input_channels=1, num_actions=3, h=224, w=224, rnn_hidden=512):
        super(RecurrentICM, self).__init__()
        
        self.num_actions = num_actions
        self.rnn_hidden = rnn_hidden
        
        # 1. Encoders
        self.img_enc = UniverseHead(input_channels, input_h=h, input_w=w)
        self.act_enc = ActionEncoder(num_actions, embedding_dim=32)
        
        # Calculate Input Dim for GRU
        self.gru_input_dim = self.img_enc.flatten_dim + 32 # Img + Act
        
        # 2. Belief Core (GRU)
        self.gru = nn.GRU(input_size=self.gru_input_dim, hidden_size=rnn_hidden, batch_first=True)
        
        # 3. Heads (Operate on Belief State h_t)
        self.decoder = Decoder(rnn_hidden, input_channels)
        
        # Inverse: (h_t, h_{t+1}) -> a_t
        self.inv_fc1 = nn.Linear(rnn_hidden * 2, 256) 
        self.inv_fc2 = nn.Linear(256, num_actions) 
        
        # Forward: (h_t, a_t) -> Predict Next *Feature* z_{t+1}
        self.fwd_fc1 = nn.Linear(rnn_hidden + num_actions, 256) 
        self.fwd_fc2 = nn.Linear(256, self.img_enc.flatten_dim) 

    def get_features(self, img_seq, prev_act_seq):
        """ Runs encoders on sequence data (No Scalars) """
        b, seq, c, h, w = img_seq.shape
        
        # Flatten time dim to run standard layers
        img_flat = img_seq.view(b * seq, c, h, w)
        
        z_img = self.img_enc(img_flat).view(b, seq, -1)
        z_act = self.act_enc(prev_act_seq) 
        
        return torch.cat([z_img, z_act], dim=2), z_img

    def forward(self, img_seq, action_seq):
        """
        img_seq: (B, T, C, H, W)
        action_seq: (B, T) - Action taken at time t
        """
        # 1. Prepare Inputs
        b, seq_len = action_seq.shape
        dummy = torch.zeros(b, 1, dtype=torch.long, device=action_seq.device)
        prev_actions = torch.cat([dummy, action_seq[:, :-1]], dim=1)
        
        # 2. Encode Inputs (Removed scl_seq)
        gru_input, z_img_real = self.get_features(img_seq, prev_actions)
        
        # 3. GRU Pass (Belief Generation)
        h_seq, _ = self.gru(gru_input)
        
        # 4. Heads
        
        # A. Reconstruction 
        recon_imgs = self.decoder(h_seq.reshape(-1, self.rnn_hidden))
        recon_imgs = recon_imgs.view(img_seq.shape)
        
        # B. Inverse Dynamics
        h_t = h_seq[:, :-1, :]
        h_tp1 = h_seq[:, 1:, :]
        
        inv_input = torch.cat([h_t, h_tp1], dim=-1)
        inv_logits = self.inv_fc2(F.relu(self.inv_fc1(inv_input)))
        
        # C. Forward Dynamics
        actions_at_t = action_seq[:, :-1]
        act_onehot = F.one_hot(actions_at_t, self.num_actions).float()
        
        fwd_input = torch.cat([h_t, act_onehot], dim=-1)
        pred_next_feat = self.fwd_fc2(F.relu(self.fwd_fc1(fwd_input)))
        
        # D. Targets
        real_next_feat = z_img_real[:, 1:, :]
        
        return inv_logits, pred_next_feat, real_next_feat, recon_imgs

    def calc_loss(self, img_seq, act_seq, lambda_inv=1.0, lambda_fwd=1.0, beta_recon=10.0):
        
        inv_logits, pred_next, real_next, recon_imgs = self.forward(img_seq, act_seq)
        
        # 1. Inverse Loss
        target_actions = act_seq[:, :-1].reshape(-1)
        inv_loss = F.cross_entropy(inv_logits.reshape(-1, self.num_actions), target_actions)
        
        # 2. Forward Loss
        fwd_loss = 0.5 * F.mse_loss(pred_next, real_next.detach(), reduction='sum')/ img_seq.size(0)
        
        # 3. Reconstruction Loss
        recon_loss = F.l1_loss(recon_imgs, img_seq)
        
        total_loss = (lambda_inv * inv_loss) + (lambda_fwd * fwd_loss) + (beta_recon * recon_loss)
        
        return total_loss, inv_loss, fwd_loss, recon_loss

# ==========================================
# 3. SEQUENCE DATASET (No Scalars)

class SequenceDataset(Dataset):
    def __init__(self, frames_list, actions_list, labels_list=None, seq_len=20):
        self.samples = []
        self.seq_len = seq_len
        self.labels_list = labels_list
        
        # Grayscale transform
        # If input frames are already [H, W], ToTensor makes it [1, H, W] automatically.
        # If input frames are [H, W, 3] (RGB), T.Grayscale(1) forces it to 1 channel.
        self.transform = T.Compose([
            T.ToTensor(),
            T.Grayscale(num_output_channels=1) 
        ])
        
        for traj_idx, (frames, acts) in enumerate(zip(frames_list, actions_list)):
            traj_len = len(frames)
            step = seq_len // 2 
            for t in range(0, traj_len - seq_len, step):
                self.samples.append((traj_idx, t))

        self.frames_list = frames_list
        self.actions_list = actions_list

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        traj_idx, start_t = self.samples[idx]
        end_t = start_t + self.seq_len
        
        # 1. Collect Data
        frames = self.frames_list[traj_idx][start_t:end_t]
        actions = self.actions_list[traj_idx][start_t:end_t]
        
        # 2. Process Inputs
        img_seq = torch.stack([self.transform(f) for f in frames])
        act_seq = torch.tensor(np.array(actions), dtype=torch.long).squeeze()
        
        # 3. Handle Ground Truth
        if self.labels_list is not None:
            raw_labels = self.labels_list[traj_idx][start_t:end_t]
            labels = []
            for lbl in raw_labels:
                if isinstance(lbl, (np.ndarray, list)):
                    labels.append(int(np.array(lbl).flatten()[0]))
                else:
                    labels.append(int(lbl))
            label_seq = torch.tensor(labels, dtype=torch.long)
            
            return img_seq, act_seq, label_seq
            
        return img_seq, act_seq


# ==========================================
# 4. ANALYSIS & VERIFICATION

def extract_features_and_labels(model, dataset, device):
    """
    Extracts h_t without scalar inputs.
    """
    model.eval()
    all_features = []
    all_labels = []
    all_images = []
    
    print(f"Extracting features from {len(dataset)} sequences...")
    
    with torch.no_grad():
        for i in range(len(dataset)):
            # 1. Get Sequence Data (No Scalar)
            img_seq, act_seq, label_seq = dataset[i]
            
            img_seq = img_seq.unsqueeze(0).to(device) 
            act_seq = act_seq.unsqueeze(0).to(device)
            
            # 2. Run Model
            b, seq_len = act_seq.shape
            dummy = torch.zeros(b, 1, dtype=torch.long, device=device)
            prev_actions = torch.cat([dummy, act_seq[:, :-1]], dim=1)
            
            gru_input, _ = model.get_features(img_seq, prev_actions)
            h_seq, _ = model.gru(gru_input) 
            
            features_flat = h_seq.squeeze(0).cpu().numpy()
            all_features.append(features_flat)
            
            labels_flat = label_seq.numpy()
            all_labels.append(labels_flat)
            
            # Images (Permute for Matplotlib: C,H,W -> H,W,C)
            # For grayscale, this results in (H, W, 1)
            imgs_flat = img_seq.squeeze(0).cpu().permute(0, 2, 3, 1).numpy()
            
            # Squeeze the last channel for easier plotting (H, W) if it is 1
            if imgs_flat.shape[-1] == 1:
                imgs_flat = imgs_flat.squeeze(-1)
                
            all_images.append(imgs_flat)

    return np.vstack(all_features), np.concatenate(all_labels), np.vstack(all_images)


def extract_features_and_labels_with_actions(model, dataset, device):
    """
    Extracts:
    1. RNN Belief State (h_t) -> Features
    2. Labels (Focused/Distracted)
    3. Actions (0, 1, 2) <- NEW
    4. Raw Images
    """
    model.eval()
    all_features = []
    all_labels = []
    all_actions = []  # Store actions here
    all_images = []
    
    print(f"Extracting features from {len(dataset)} sequences...")
    
    with torch.no_grad():
        for i in range(len(dataset)):
            # 1. Get Sequence Data
            img_seq, act_seq, label_seq = dataset[i]
            
            # Prepare Inputs
            img_seq = img_seq.unsqueeze(0).to(device) # (1, Seq, C, H, W)
            act_seq = act_seq.unsqueeze(0).to(device)
            
            # 2. Run Model to get Belief State (h)
            b, seq_len = act_seq.shape
            dummy = torch.zeros(b, 1, dtype=torch.long, device=device)
            prev_actions = torch.cat([dummy, act_seq[:, :-1]], dim=1)
            
            gru_input, _ = model.get_features(img_seq, prev_actions)
            h_seq, _ = model.gru(gru_input) # (1, Seq, Hidden)
            
            # 3. Store Data (Flatten time dimension)
            
            # Features
            features_flat = h_seq.squeeze(0).cpu().numpy()
            all_features.append(features_flat)
            
            # Labels
            labels_flat = label_seq.numpy()
            all_labels.append(labels_flat)
            
            # Actions (NEW)
            actions_flat = act_seq.squeeze(0).cpu().numpy()
            all_actions.append(actions_flat)
            
            # Images
            imgs_flat = img_seq.squeeze(0).cpu().permute(0, 2, 3, 1).numpy()
            all_images.append(imgs_flat)

    # Stack everything
    return (np.vstack(all_features), 
            np.concatenate(all_labels), 
            np.concatenate(all_actions), # Return combined actions 
            np.vstack(all_images))


def visualize_tsne(X, y):
    print("Running PCA + t-SNE...")
    X_pca = PCA(n_components=50).fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='random')
    X_embedded = tsne.fit_transform(X_pca)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(X_embedded[y==0, 0], X_embedded[y==0, 1], c='blue', label='Focused', alpha=0.5, s=10)
    plt.scatter(X_embedded[y==1, 0], X_embedded[y==1, 1], c='red', label='Distracted', alpha=0.5, s=10)
    plt.title("Unimodal (No Scalars) Latent Space")
    plt.legend()
    plt.show()

def visualize_tsne_images(X, y, images, num_images_to_show=40, zoom=0.2):
    print("Running PCA + t-SNE...")
    X_pca = PCA(n_components=50).fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='random')
    X_embedded = tsne.fit_transform(X_pca)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.scatter(X_embedded[y==0, 0], X_embedded[y==0, 1], c='blue', label='Focused', alpha=0.3, s=20)
    ax.scatter(X_embedded[y==1, 0], X_embedded[y==1, 1], c='red', label='Distracted', alpha=0.3, s=20)
    
    print(f"Overlaying {num_images_to_show} images...")
    total_samples = len(X)
    shown_indices = np.random.choice(total_samples, min(total_samples, num_images_to_show), replace=False)
    
    for idx in shown_indices:
        x_coord, y_coord = X_embedded[idx]
        img_data = images[idx]
        
        # cmap='gray' logic implicitly via OffsetImage
        # OffsetImage handles (H,W) arrays as grayscale automatically if no channel dim
        im = OffsetImage(img_data, zoom=zoom, cmap='gray') 
        
        border_color = 'red' if y[idx] == 1 else 'blue'
        ab = AnnotationBbox(im, (x_coord, y_coord), frameon=True, pad=0.2)
        ab.patch.set_edgecolor(border_color)
        ab.patch.set_linewidth(1.5)
        ax.add_artist(ab)

    ax.set_title("Unimodal Latent Space (with Image Overlays)")
    ax.legend(loc='upper right')
    plt.show()

def visualize_tsne_images_distracted(X, y, images, num_images_to_show=40, zoom=0.2):
    print("Running PCA + t-SNE...")
    X_pca = PCA(n_components=50).fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='random')
    X_embedded = tsne.fit_transform(X_pca)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.scatter(X_embedded[y==0, 0], X_embedded[y==0, 1], c='blue', label='Focused', alpha=0.1, s=20) 
    ax.scatter(X_embedded[y==1, 0], X_embedded[y==1, 1], c='red', label='Distracted', alpha=0.6, s=20)
    
    print(f"Overlaying {num_images_to_show} distracted images...")
    distracted_indices = np.where(y == 1)[0]
    if len(distracted_indices) == 0:
        print("No distracted samples found to plot!")
        plt.show()
        return

    actual_num = min(len(distracted_indices), num_images_to_show)
    shown_indices = np.random.choice(distracted_indices, actual_num, replace=False)
    
    for idx in shown_indices:
        x_coord, y_coord = X_embedded[idx]
        img_data = images[idx]
        #cmap='gray'
        im = OffsetImage(img_data, zoom=zoom, cmap='gray') 
        border_color = 'red'
        ab = AnnotationBbox(im, (x_coord, y_coord), frameon=True, pad=0.1)
        ab.patch.set_edgecolor(border_color)
        ab.patch.set_linewidth(1.5)
        ax.add_artist(ab)

    ax.set_title("Unimodal Latent Space (Distracted Samples Highlighted)")
    ax.legend(loc='upper right')
    plt.show()

def visualize_tsne_by_action(X, actions):
    """
    X: Belief states (N, hidden_dim)
    actions: Array of shape (N,) containing 0, 1, 2
    """
    print("Running PCA + t-SNE...")
    
    # 1. Reduce Dimensions
    # Uses PCA first to reduce noise, then t-SNE
    X_pca = PCA(n_components=50).fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='random')
    X_embedded = tsne.fit_transform(X_pca)
    
    # 2. Setup Plot
    plt.figure(figsize=(12, 10))
    
    # colors and labels
    # Action 0: On-road (Safe) -> Green
    # Action 1: Short Off-road (Warning) -> Orange
    # Action 2: Long Off-road (Danger) -> Red
    
    # Plot Action 0 (On-road)
    mask_0 = (actions == 0)
    plt.scatter(X_embedded[mask_0, 0], X_embedded[mask_0, 1], 
                c='green', label='Action 0: On-road (<0.1s)+Short Off-road (0.1s - 2s)', 
                alpha=0.3, s=15)

    # Plot Action 1 (Short Glance)
    mask_1 = (actions == 1)
    plt.scatter(X_embedded[mask_1, 0], X_embedded[mask_1, 1], 
                c='red', label='Action 1: Long Off-road (>2s)', 
                alpha=0.6, s=25)

    
    plt.title("Latent Space Distribution by Driver Action")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

class BCPolicyHead(nn.Module):
    """
    Maps Belief State (h_t) -> Action Logits
    Simple MLP: Linear -> ReLU -> Linear
    """
    def __init__(self, input_dim, num_actions, hidden_dim=128):
        super(BCPolicyHead, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_actions)
        )

    def forward(self, h_t):
        return self.net(h_t)

class BCAgent(nn.Module):
    """
    Wraps the World Model (RecurrentICM) and the Policy Head.
    """
    def __init__(self, world_model, num_actions, freeze_world_model=True):
        super(BCAgent, self).__init__()
        self.world_model = world_model
        self.policy = BCPolicyHead(world_model.rnn_hidden, num_actions)
        
        if freeze_world_model:
            for param in self.world_model.parameters():
                param.requires_grad = False
            print("World Model weights frozen.")
        else:
            print("World Model weights trainable (Fine-tuning).")

    def forward(self, img_seq, action_seq):
        """
        Args:
            img_seq: (B, T, C, H, W)
            action_seq: (B, T) - The Expert Actions
        """
        # 1. Prepare Inputs for World Model (Teacher Forcing)
        # We need the "previous action" to update the RNN state.
        b, seq_len = action_seq.shape
        device = action_seq.device
        
        # Shift actions right to create 'prev_actions'
        # [a_0, a_1, a_2] -> [0, a_0, a_1]
        dummy = torch.zeros(b, 1, dtype=torch.long, device=device)
        prev_actions = torch.cat([dummy, action_seq[:, :-1]], dim=1)
        
        # 2. Get Belief States (h_seq) from World Model
        # We explicitly call parts of the model to get the hidden states
        gru_input, _ = self.world_model.get_features(img_seq, prev_actions)
        h_seq, _ = self.world_model.gru(gru_input) # (B, T, rnn_hidden)
        
        # 3. Predict Actions using Policy Head
        # We flatten the time dimension to pass through the MLP
        h_flat = h_seq.reshape(-1, self.world_model.rnn_hidden)
        action_logits = self.policy(h_flat)
        
        return action_logits
    
    def get_action(self, h_prev, current_img, prev_action):
        """
        Single-step inference for testing.
        """
        if current_img.dim() == 3: 
            current_img = current_img.unsqueeze(0).unsqueeze(0)
        elif current_img.dim() == 4: 
            current_img = current_img.unsqueeze(1)
        if prev_action.dim() == 0: 
            prev_action = prev_action.unsqueeze(0).unsqueeze(0)
        elif prev_action.dim() == 1: # Vector (Batch)
            prev_action = prev_action.unsqueeze(1)
        
        # Get features
        gru_input, _ = self.world_model.get_features(current_img, prev_action)
        
        # Update GRU
        # h_prev must be (1, 1, Hidden) or (1, B, Hidden) for GRU
        _, h_next = self.world_model.gru(gru_input, h_prev)
        
        # Policy
        # h_next is (Num_Layers, B, Hidden) -> Squeeze to (B, Hidden)
        logits = self.policy(h_next.squeeze(0))
        probs = F.softmax(logits, dim=-1)
        action = torch.argmax(probs, dim=-1)
        
        return action.item(), h_next

def run_inference(agent, env_imgs, device):
    """
    Simulated deployment.
    env_imgs: List of frames representing a new episode.
    """
    agent.eval()
    
    # Initialize hidden state for GRU (1, 1, Hidden)
    h_t = torch.zeros(1, 1, agent.world_model.rnn_hidden, device=device)
    
    # Initial action (e.g., 0 for 'do nothing' or start)
    prev_action = torch.tensor([0], device=device, dtype=torch.long) # Scalar
    
    predicted_actions = []
    
    with torch.no_grad():
        for i, frame in enumerate(env_imgs):
            # Preprocess Frame
            # Assuming frame is already transformed/grayscale
            # Add batch and channel dims: (1, 1, H, W)
            frame_tensor = frame.to(device)
            
            # Get Action
            action, h_t = agent.get_action(h_t, frame_tensor, prev_action)
            
            predicted_actions.append(action)
            
            # Update prev_action for next step
            prev_action = torch.tensor([action], device=device, dtype=torch.long)
            
    return predicted_actions


def prepare_full_trajectory(raw_frames):
    """
    Prepares a raw list of frames for inference.
    Applies the same Grayscale + Tensor transform as the training set.
    """
    transform = T.Compose([
        T.ToTensor(),
        T.Grayscale(num_output_channels=1)
    ])
    # Apply transform to every frame in the list
    processed_frames = [transform(f) for f in raw_frames]
    return processed_frames


def visualize_trajectory_performance(agent, frames_list, actions_list, traj_idx, device):
    print(f"--- Visualizing Trajectory {traj_idx} ---")
    
    # 1. Get Data
    raw_frames = frames_list[traj_idx]
    expert_actions = actions_list[traj_idx]
    
    # 2. Preprocess
    env_imgs = prepare_full_trajectory(raw_frames)
    
    # 3. Agent "Drives" (Inference)
    # We pass the processed frames to your run_inference function
    predicted_actions = run_inference(agent, env_imgs, device)
    
    # 4. Plotting
    # Move tensors to CPU lists for plotting
    pred_plot = [p.item() if isinstance(p, torch.Tensor) else p for p in predicted_actions]
    expert_plot = [e if isinstance(e, int) else e.item() for e in expert_actions]
    
    # Fix length mismatch if any (inference might be off by 1 depending on start)
    min_len = min(len(pred_plot), len(expert_plot))
    pred_plot = pred_plot[:min_len]
    expert_plot = expert_plot[:min_len]
    time_steps = range(min_len)

    plt.figure(figsize=(15, 5))
    
    # Plot Expert
    plt.step(time_steps, expert_plot, label='Expert (Ground Truth)', 
             where='mid', color='black', linestyle='--', alpha=0.6, linewidth=2)
    
    # Plot Agent
    plt.step(time_steps, pred_plot, label='BC Agent (Predicted)', 
             where='mid', color='blue', alpha=0.8, linewidth=1.5)

    # Formatting
    plt.yticks([0, 1, 2], ['Straight (0)', 'Right (1)', 'Left (2)']) # Adjust labels to your map
    plt.xlabel("Time Step (Frames)")
    plt.ylabel("Action")
    plt.title(f"Trajectory {traj_idx}: Behavioral Cloning Performance")
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    plt.show()

    # Calculate match percentage for this specific run
    matches = sum([1 for p, e in zip(pred_plot, expert_plot) if p == e])
    print(f"Trajectory Agreement: {matches/min_len * 100:.2f}%")


def evaluate_bc_agent(agent, dataset, device):
    agent.eval()
    
    all_preds = []
    all_targets = []
    all_distraction_labels = [] # 0=Focused, 1=Distracted
    
    print("Running Full Evaluation...")
    
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    with torch.no_grad():
        for img_seq, act_seq, label_seq in loader:
            img_seq = img_seq.to(device)
            act_seq = act_seq.to(device)
            
            # Forward pass (Open Loop / Teacher Forcing for Evaluation)
            # We use teacher forcing here to see if the model knows the right action
            # given the correct context.
            logits = agent(img_seq, act_seq)
            
            # Predictions
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            # Targets (Flattened)
            targets = act_seq.view(-1).cpu().numpy()
            
            # Distraction Labels (Flattened)
            dist_labels = label_seq.view(-1).cpu().numpy()
            
            all_preds.extend(preds)
            all_targets.extend(targets)
            all_distraction_labels.extend(dist_labels)
            
    # --- Metrics ---
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_distraction_labels = np.array(all_distraction_labels)
    
    # 1. Overall Report
    print("\n=== Overall Classification Report ===")
    print(classification_report(all_targets, all_preds, target_names=['Straight', 'Right']))
    
    # 2. Focused vs Distracted Analysis
    print("\n=== Robustness Analysis: Focused vs. Distracted ===")
    
    # Mask for Focused (0)
    mask_focused = (all_distraction_labels == 0)
    acc_focused = np.mean(all_preds[mask_focused] == all_targets[mask_focused])
    print(f"Accuracy (Focused Segments):    {acc_focused*100:.2f}%")
    
    # Mask for Distracted (1)
    mask_distracted = (all_distraction_labels == 1)
    if np.sum(mask_distracted) > 0:
        acc_distracted = np.mean(all_preds[mask_distracted] == all_targets[mask_distracted])
        print(f"Accuracy (Distracted Segments): {acc_distracted*100:.2f}%")
        print(f"Performance Drop due to Distraction: {(acc_focused - acc_distracted)*100:.2f} percentage points")
    else:
        print("No distracted segments found in dataset.")


if __name__ == "__main__":
    BATCH_SIZE = 8   
    SEQ_LEN = 16     
    EPOCHS_PHASE1 = 100
    # --- Configuration ---
    BATCH_SIZE_PHASE2 = 8
    EPOCHS_PHASE2 = 500 #500
    LR_PHASE2 = 3e-4
    TRAIN_RATIO = 0.8 # 80% Train, 20% Test
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training on: {device}")

    # --- Load Data (Combine Two Drivers) ---
    data = np.load("./Arjun/processed/dataset_corrected.npz", allow_pickle=True)
    frames_list = data["frames_list"]
    actions_list = data["act"]
    groundTruth = data["groundTruth"]

    # Function to remap actions
    # Old 0 (On-road)       -> New 0 (Safe)
    # Old 1 (Short Glance)  -> New 0 (Safe)
    # Old 2 (Long Glance)   -> New 1 (Dangerous)

    new_actions_list = []

    for seq in actions_list:
        # numpy array to make element-wise operations easy
        seq_array = np.array(seq)
        
        # Create new array of zeros
        new_seq = np.zeros_like(seq_array)
        
        # Set 1 where old action was 2
        #new_seq[seq_array == 1] = 1
        new_seq[seq_array == 2] = 1
        # Everything else remains 0, which covers old 0 and old 1
        
        new_actions_list.append(new_seq)

    # Replace the old list
    actions_list = new_actions_list

    print("Actions remapped. New classes: 0 (Safe/Short), 1 (Dangerous)")

    # --- SPLIT DATA: Train vs Test ---
    # We split by Trajectory Index to ensure test sequences are completely unseen
    total_trajectories = len(frames_list)
    indices = list(range(total_trajectories))
    random.seed(42) # Fixed seed for reproducibility
    random.shuffle(indices)

    split_idx = int(total_trajectories * TRAIN_RATIO)
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    print(f"Total Trajectories: {total_trajectories} | Train: {len(train_indices)} | Test: {len(test_indices)}")

    # Helper to slice lists based on indices
    def subset_list(original_list, indices):
        return [original_list[i] for i in indices]

    # Create Train Lists
    train_frames = subset_list(frames_list, train_indices)
    train_actions = subset_list(actions_list, train_indices)
    train_labels = subset_list(groundTruth, train_indices)

    # Create Test Lists
    test_frames = subset_list(frames_list, test_indices)
    test_actions = subset_list(actions_list, test_indices)
    test_labels = subset_list(groundTruth, test_indices)

    # --- Create Sequence Dataset (Unimodal) ---
    #dataset = SequenceDataset(frames_list, actions_list, labels_list=groundTruth, seq_len=SEQ_LEN)
    #dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    # Train Dataset
    train_dataset = SequenceDataset(train_frames, train_actions, labels_list=train_labels, seq_len=SEQ_LEN)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Test Dataset (used for evaluation)
    test_dataset = SequenceDataset(test_frames, test_actions, labels_list=test_labels, seq_len=SEQ_LEN)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # --- Initialize Model (Unimodal - 1 Channel) ---
    model = RecurrentICM(input_channels=1, num_actions=2, h=224, w=224).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # --- Train ---
    model.train()
    for epoch in range(EPOCHS_PHASE1):
        total_loss_val = 0
        
        for batch_idx, (img_seq, act_seq, _) in enumerate(train_loader):
            img_seq = img_seq.to(device)
            act_seq = act_seq.to(device)
            
            loss, inv, fwd, recon = model.calc_loss(img_seq, act_seq, lambda_inv=1.0, lambda_fwd=1.0, beta_recon=0.0)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss_val += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch} [{batch_idx}] Loss: {loss.item():.4f} "
                      f"(Inv: {inv.item():.4f}, Fwd: {fwd.item():.4f}, Rec: {recon.item():.4f})")
                
    # 1. t-SNE Analysis
    X, y, images = extract_features_and_labels(model, test_dataset, device)
    
    visualize_tsne(X, y)
    #visualize_tsne_images(X, y, images, num_images_to_show=len(images), zoom=0.15)
    visualize_tsne_images_distracted(X, y, images, num_images_to_show=len(images), zoom=0.15)
    features, labels, actions, images = extract_features_and_labels_with_actions(model, test_dataset, device)
    visualize_tsne_by_action(features, actions)


    ###----PHASE 2-----
    # Create DataLoader
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE_PHASE2, shuffle=True)
    
    # Initialize BC Agent
    # Passing the existing RecurrentICM here
    agent = BCAgent(world_model=model, num_actions=2, freeze_world_model=True).to(device)

    # Optimizer (Only optimize the policy if world model is frozen)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, agent.parameters()), lr=LR_PHASE2)
    #criterion = nn.CrossEntropyLoss(weight=class_weights) #can remove weights here to treat all actions with same weight
    criterion = nn.CrossEntropyLoss()
    print("Starting Behavioral Cloning...")
    
    # --- 2. Training Loop ---
    agent.train()

    for epoch in range(EPOCHS_PHASE2):
        total_loss = 0
        correct = 0
        total_samples = 0
        
        for batch_idx, (img_seq, act_seq, _) in enumerate(train_loader):
            img_seq = img_seq.to(device)
            act_seq = act_seq.to(device) # Shape: (B, T)
            
            # Forward Pass
            # logits shape: (B*T, Num_Actions)
            logits = agent(img_seq, act_seq)
            
            # Prepare Targets
            # We flatten the expert action sequence to match logits
            targets = act_seq.view(-1)
            
            # Loss Calculation
            loss = criterion(logits, targets)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == targets).sum().item()
            total_samples += targets.size(0)
            
        avg_loss = total_loss / len(train_loader)
        accuracy = 100.0 * correct / total_samples
        
        print(f"Epoch {epoch+1}/{EPOCHS_PHASE2} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}%")
        
    print("BC Training Complete.")

    # ==========================================
    print("\n--- Evaluation on Test Data ---")

    # 1. Visualize specific trajectories from the TEST set
    # We iterate through the first 5 trajectories in the TEST set
    num_viz = min(5, len(test_frames))
    for i in range(num_viz):
        print(f"Visualizing Test Trajectory {i}...")
        visualize_trajectory_performance(agent, test_frames, test_actions, traj_idx=i, device=device)

    # 2. Quantitative Evaluation on full TEST dataset
    evaluate_bc_agent(agent, test_dataset, device)