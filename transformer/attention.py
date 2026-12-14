import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim,num_heads,dropout=0.1):
        super().__init__()
        assert embed_dim%num_heads ==0

        self.key=nn.Linear(embed_dim,embed_dim)
        self.value=nn.Linear(embed_dim,embed_dim)
        self.query=nn.Linear(embed_dim,embed_dim)

        self.proj=nn.Linear(embed_dim,embed_dim)

        self.attn_drop=nn.Dropout(dropout)

        self.n_head=num_heads
        self.embed_dim=embed_dim
        self.head_dim=self.embed_dim // self.n_head


    def forward(self,query,key,value,attn_mask=None):
        N,S,E=query.shape
        N,T,E=key.shape

        H=self.n_head
        dh=self.head_dim

        Q=self.query(query)
        K=self.key(key)
        V=self.value(value)

        Q=Q.reshape(N,S,H,dh).transpose(1,2)
        K=K.reshape(N,T,H,dh).transpose(1,2)
        V=V.reshape(N,T,H,dh).transpose(1,2)

        scores=torch.matmul(Q,K.transpose(-2,-1))
        scores=scores/math.sqrt(dh)

        if attn_mask is not None:
            scores=scores.masked_fill(attn_mask==0,float("-inf"))

        weights=torch.softmax(scores,dim=-1)
        weights=self.attn_drop(weights)

        context=torch.matmul(weights,V)
        context=context.transpose(1,2).reshape(N,S,E)
        output=self.proj(context)

        return output




class PositionalEncoding(nn.Module):
    def __init__(self,embed_dim,dropout=0.1,max_len=5000):
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        assert embed_dim %2 ==0

        pe=torch.zeros(1,max_len,embed_dim)
        position=torch.arange(max_len,dtype=torch.float32).unsqueeze(1)
        dims=torch.arange(0,embed_dim,2,dtype=torch.float32)
        frequency=10000.00**(-dims/embed_dim)

        angles=position*frequency

        pe[0,:,0::2]=torch.sin(angles)
        pe[0,:,1::2]=torch.cos(angles)

        self.register_buffer('pe',pe)


    def forward(self,x):
        N,S,D=x.shape

        position_encoding=self.pe[:,:S,:]
        output=x+position_encoding
        output=self.dropout(output)

        return output


    


class FeedForwardNetwork(nn.Module):
    def __init__(self,embed_dim,ffn_dim,dropout=0.1):
        super().__init__()

        self.fc1=nn.Linear(embed_dim,ffn_dim)
        self.gelu=nn.GELU()
        self.fc2=nn.Linear(ffn_dim,embed_dim)
        self.dropout=nn.Dropout(dropout)

    def forward(self,x):
        output=self.fc2(self.dropout(self.gelu(self.fc1(x))))

        return output


class TransformerEncoderLayer(nn.Module):
    def __init__(self,input_dim,num_heads,dim_feedforward=2048,dropout=0.1):
        super().__init__()
        self.self_attn=MultiHeadAttention(input_dim,num_heads,dropout)
        self.ffn=FeedForwardNetwork(input_dim,dim_feedforward,dropout)

        self.norm_self=nn.LayerNorm(input_dim)
        self.norm_ffn=nn.LayerNorm(input_dim)

        self.dropout_self=nn.Dropout(dropout)
        self.dropout_ffn=nn.Dropout(dropout)

    def forward(self,src,src_mask=None):

        # self attention
        shortcut=src
        src=self.self_attn(src,src,src,src_mask)
        src=self.dropout_self(src)
        src=src+shortcut
        src=self.norm_self(src)

        # feed forward

        shortcut=src
        src=self.ffn(src)
        src=self.dropout_ffn(src)
        src=shortcut+src
        src=self.norm_ffn(src)

        return src


class TransformerDecoderLayer(nn.Module):
    def __init__(self,input_dim,num_heads,dim_feedforward=2048,dropout=0.1):
        super().__init__()

        self.self_attn=MultiHeadAttention(input_dim,num_heads,dropout)
        self.cross_attn=MultiHeadAttention(input_dim,num_heads,dropout)

        self.ffn=FeedForwardNetwork(input_dim,dim_feedforward,dropout)

        self.norm_self=nn.LayerNorm(input_dim)
        self.norm_cross=nn.LayerNorm(input_dim)
        self.norm_ffn=nn.LayerNorm(input_dim)

        self.dropout_self=nn.Dropout(dropout)
        self.dropout_cross=nn.Dropout(dropout)
        self.dropout_ffn=nn.Dropout(dropout)

    def forward(self,tgt,memory,tgt_mask=None):
        # self attention
        shortcut=tgt
        tgt=self.self_attn(tgt,tgt,tgt,tgt_mask)
        tgt=self.dropout_self(tgt)
        tgt=shortcut+tgt
        tgt=self.norm_self(tgt)

        # cross attention
        shortcut=tgt
        tgt=self.cross_attn(tgt,memory,memory)
        tgt=self.dropout_cross(tgt)
        tgt=shortcut+tgt
        tgt=self.norm_cross(tgt)

        # feed forward
        shortcut=tgt
        tgt=self.ffn(tgt)
        tgt=self.dropout_ffn(tgt)
        tgt=shortcut+tgt
        tgt=self.norm_ffn(tgt)

        return tgt
