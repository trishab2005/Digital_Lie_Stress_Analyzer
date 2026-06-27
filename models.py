import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import random

# Set random seeds for reproducibility
torch.manual_seed(42)
random.seed(42)

# ==========================================
# 1. MULTI-HEAD CROSS-ATTENTION CORE
# ==========================================
class MultiHeadCrossAttention(nn.Module):
    """
    Fuses acoustic features onto textual semantics.
    Uses text tokens as Queries (Q), acoustic frames as Keys (K) and Values (V).
    """
    def __init__(self, d_model, num_heads):
        super(MultiHeadCrossAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear Projections
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        self.out_proj = nn.Linear(d_model, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, text_seq, audio_seq, text_mask=None):
        batch_size = text_seq.size(0)
        residual = text_seq
        
        # Project and split dimensions into heads: [Batch, num_heads, Seq_Len, d_k]
        Q = self.w_q(text_seq).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(audio_seq).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(audio_seq).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled Dot-Product Attention Calculation
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        
        if text_mask is not None:
            mask = text_mask.unsqueeze(1).unsqueeze(-1)
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Structural context aggregation
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Final residual connection and normalization
        output = self.out_proj(context)
        output = self.layer_norm(residual + self.dropout(output))
        
        return output, attn_weights

# ==========================================
# 2. CORE CSAM-NET MODEL ARCHITECTURE
# ==========================================
class CSAMNet(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512, num_heads=8):
        super(CSAMNet, self).__init__()
        
        # Feature mapping from upstream backbones (DeBERTa and HuBERT)
        self.text_projection = nn.Linear(input_dim, hidden_dim)
        self.speech_projection = nn.Linear(input_dim, hidden_dim)
        
        # Cross-Modal Attention Engine
        self.cross_attention = MultiHeadCrossAttention(d_model=hidden_dim, num_heads=num_heads)
        
        # Feature pooling layers
        self.text_pooling = nn.AdaptiveAvgPool1d(1)
        self.speech_pooling = nn.AdaptiveAvgPool1d(1)
        self.fused_pooling = nn.AdaptiveAvgPool1d(1)
        
        # Linear Binary Deception Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1) # Raw logits output
        )

    def forward(self, text_embeddings, speech_embeddings, text_mask=None):
        # Shape inputs into matching hidden state representations
        t_feat = F.relu(self.text_projection(text_embeddings))    
        s_feat = F.relu(self.speech_projection(speech_embeddings))  
        
        # Compute alignment metrics via cross-attention matrix mapping
        fused_text_vectors, attn_weights = self.cross_attention(t_feat, s_feat, text_mask=text_mask)
        
        # Transform sequences into localized vector embeddings for loss computations
        pooled_text = self.text_pooling(t_feat.permute(0, 2, 1)).squeeze(-1)
        pooled_speech = self.speech_pooling(s_feat.permute(0, 2, 1)).squeeze(-1)
        pooled_fused = self.fused_pooling(fused_text_vectors.permute(0, 2, 1)).squeeze(-1)
        
        logits = self.classifier(pooled_fused)
        
        return logits, pooled_text, pooled_speech, attn_weights

# ==========================================
# 3. MULTI-TASK LOSS FUNCTIONS
# ==========================================
class CSAMLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(CSAMLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.temperature = temperature

    def forward(self, logits, targets, text_proj, speech_proj):
        # Task 1 Loss: Primary Deception Label Classification
        bce_loss = self.bce(logits.view(-1), targets.float())
        
        # Task 2 Loss: Contrastive Misalignment Tracking (Contradiction Index)
        text_norm = F.normalize(text_proj, dim=-1)
        speech_norm = F.normalize(speech_proj, dim=-1)
        
        similarity_matrix = torch.matmul(text_norm, speech_norm.T) / self.temperature
        labels = torch.arange(logits.size(0)).to(logits.device)
        
        contrastive_loss = F.cross_entropy(similarity_matrix, labels)
        
        return bce_loss, contrastive_loss

# ==========================================
# 4. GRADIENT SURGERY (PCGrad) OPTIMIZER
# ==========================================
class GradientSurgeryOptimizer:
    """
    Prevents Multi-Task gradient interference between audio stress features
    and text structures during shared layer optimization steps.
    """
    def __init__(self, optimizer, model_parameters):
        self.optimizer = optimizer
        self.parameters = [p for p in model_parameters if p.requires_grad]

    def zero_grad(self):
        self.optimizer.zero_grad()

    def pc_backward(self, loss_list):
        task_grads = []
        
        # Compute and capture independent gradient directions per loss objective
        for loss in loss_list:
            self.optimizer.zero_grad()
            loss.backward(retain_graph=True)
            
            grads = []
            for p in self.parameters:
                if p.grad is not None:
                    grads.append(p.grad.detach().clone().flatten())
                else:
                    grads.append(torch.zeros_like(p).flatten())
            task_grads.append(torch.cat(grads))
            
        self.optimizer.zero_grad()
        
        # Randomize sequence orders to cancel out backpropagation calculation biases
        num_tasks = len(loss_list)
        task_indices = list(range(num_tasks))
        random.shuffle(task_indices)
        
        projected_task_grads = copy.deepcopy(task_grads)
        for i in task_indices:
            other_indices = [j for j in task_indices if j != i]
            random.shuffle(other_indices)
            
            for j in other_indices:
                g_i = projected_task_grads[i]
                g_j = task_grads[j]
                
                # Check for vector opposition (clashing gradients)
                dot_product = torch.dot(g_i, g_j)
                if dot_product < 0:
                    # Execute normal-plane projection surgery
                    projected_task_grads[i] -= (dot_product / (torch.norm(g_j) ** 2 + 1e-8)) * g_j
                    
        # Apply unified, conflict-free gradients back into model parameters
        unified_grad = torch.stack(projected_task_grads).sum(dim=0)
        
        pointer = 0
        for p in self.parameters:
            num_param = p.numel()
            p.grad = unified_grad[pointer:pointer + num_param].view_as(p).clone()
            pointer += num_param

    def step(self):
        self.optimizer.step()
