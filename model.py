import torch
import torch.nn as nn
import torch.nn.functional as F

class TextCNNClassifier(nn.Module):
    """
    A lightweight CNN for text classification.
    Avoids RNNs and Transformers by using 1D convolutions + max-pooling.
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        num_classes: int,
        pad_idx: int,
        filter_sizes: tuple[int, ...] = (3, 4, 5),
        num_filters: int = 100,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )
        # one conv layer per filter size
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embed_dim,
                out_channels=num_filters,
                kernel_size=fs
            )
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        # linear layer to map concatenated feature maps to num_classes
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len]
        embedded = self.embedding(x)                # [B, seq_len, E]
        embedded = embedded.permute(0, 2, 1)        # [B, E, seq_len]
        
        # apply conv + relu
        conv_outputs = [
            F.relu(conv(embedded))                 # [B, num_filters, L_out]
            for conv in self.convs
        ]
        # max-over-time pooling
        pooled = [
            F.max_pool1d(co, kernel_size=co.shape[2]).squeeze(2)
            for co in conv_outputs                 # [B, num_filters]
        ]
        # concatenate along filter dimension
        cat = torch.cat(pooled, dim=1)             # [B, num_filters * len(filter_sizes)]
        dropped = self.dropout(cat)
        logits = self.fc(dropped)                  # [B, num_classes]
        return logits

class TextCNNBase(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        pad_idx: int,
        filter_sizes=(3,4,5),
        num_filters=100,
        dropout=0.5
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim,
                      out_channels=num_filters,
                      kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.feature_dim = num_filters * len(filter_sizes)

    def forward_emb(self, x):
        emb = self.embedding(x).permute(0,2,1)  # [B, E, L]
        convs = [F.relu(conv(emb)) for conv in self.convs]
        pools = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in convs]
        feat = torch.cat(pools, dim=1)
        return self.dropout(feat) 

class DetailCNNClassifier(nn.Module):
    """
    TextCNN + CallCategory embedding concatenated into final FC.
    """
    def __init__(self,
                 vocab_size:int,
                 embed_dim:int,
                 num_call_classes:int,
                 call_emb_dim:int,
                 num_detail_classes:int,
                 pad_idx:int,
                 filter_sizes = (3,4,5),
                 num_filters = 100,
                 dropout = 0.5):
        super().__init__()
        # base CNN
        self.cnn = TextCNNBase(vocab_size=vocab_size, embed_dim=embed_dim, pad_idx=pad_idx,filter_sizes=filter_sizes,
                                     num_filters=num_filters,dropout=dropout)
        # small embedding for the call-type
        self.call_embedding = nn.Embedding(num_call_classes, call_emb_dim)
        total_dim = self.cnn.feature_dim + call_emb_dim
        # final layer sees [text_feats | call_emb]
        self.fc = nn.Linear(total_dim,num_detail_classes)

    def forward(self, text, call_labels):
        """
        text: LongTensor [B, L]
        call_labels: LongTensor [B]
        """
        txt_feat = self.cnn.forward_emb(text)      # [B, F]
        call_feat = self.call_embedding(call_labels) # [B, call_emb_dim]
        combined = torch.cat([txt_feat, call_feat], dim=1)
        return self.fc(combined)       # [B, num_detail_classes]

class CategoryCNNClassifier(nn.Module):
    def __init__(self,
                 vocab_size:int, embed_dim:int,
                 num_call_classes:int, call_emb_dim:int,
                 num_detail_classes:int, detail_emb_dim:int,
                 num_cat_classes:int, pad_idx:int,
                 filter_sizes=(3,4,5),num_filters=100,dropout=0.5):
        super().__init__()
        self.cnn = TextCNNBase(vocab_size=vocab_size, embed_dim=embed_dim, 
                                     pad_idx=pad_idx,filter_sizes=filter_sizes,
                                     num_filters=num_filters,dropout=dropout)
        self.call_embedding   = nn.Embedding(num_call_classes,  call_emb_dim)
        self.detail_embedding = nn.Embedding(num_detail_classes, detail_emb_dim)
        total_dim = self.cnn.feature_dim + call_emb_dim + detail_emb_dim
        self.fc = nn.Linear(total_dim, num_cat_classes)

    def forward(self, text, call_labels, detail_labels):
        txt_feat    = self.cnn.forward_emb(text)
        call_feat   = self.call_embedding(call_labels)
        detail_feat = self.detail_embedding(detail_labels)
        cat_feat    = torch.cat([txt_feat, call_feat, detail_feat], dim=1)
        return self.fc(cat_feat)