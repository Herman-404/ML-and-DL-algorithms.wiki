`# 注：取自 hugging face 团队实现的基于 pytorch 的 BERT 模型
# 代码分析目标：了解Bert注意力计算过程中的维度变化
# 变量符号介绍：B: batch_size| S: sequence_len| N: self.num_attention_heads| H: config.hidden_size|
# 变量含义解释：B: 单批次训练量| S: 单序列长度    | N: 抽头个数                 | H: Bert隐层大小        |
# 变量取值举例：B: 32        | S: 128         | N: 8                       | H: 768               |

class BERTSelfAttention(nn.Module):
    # BERT 的 Self-Attention 类
    def __init__(self, config):
        # 初始化函数
        super(BERTSelfAttention, self).__init__()
        # H必须能被N整除(bert内H为768)
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (config.hidden_size, config.num_attention_heads))
        # N
        self.num_attention_heads = config.num_attention_heads
        # 多头的每层size为[H/N](768/8)
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        # 同H大小
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        # Wq Wk Wv参数矩阵，尺寸为[H, H](768, 768)
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

    # 维度转换函数，输入尺寸：[B, S, H](32, 128, 768)， 输出尺寸：[B, N, S, H/N](32, 8, 128, 768/8)
    def transpose_for_scores(self, x):
        # new_x_shape = [B, S, N, H/N](32, 128, 8, 768/8)
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        # x.shape = [B, N, S, H/N](32, 8, 128, 768/8)
        return x.permute(0, 2, 1, 3)

    # 前向传播函数，输入尺寸：[B, S, H](32, 128, 768)， 输出尺寸：[B, S, H](32, 128, 768)
    def forward(self, hidden_states):

        # Q K V 矩阵 尺寸为[B, S, H](32, 128, 768)
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        # 转置后Q K V 矩阵尺寸为[B, N, S, H/N](32, 8, 128, 768/8)
        query_layer = self.transpose_for_scores(mixed_query_layer) 
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # 将"query"和"key"点乘，得到未经处理注意力值
        # attention_scores 尺寸为[B, N, S, S](32, 8, 128, 128)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        # 标准化，避免内积过大
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        # 使用 softmax 函数将注意力值标准化成概率值
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # context_layer = softmax(Q * K^T) * V, 尺寸为[B, N, S, H/N](32, 8, 128, 768/8)
        context_layer = torch.matmul(attention_probs, value_layer)
        # 调整维度， 尺寸为[B, S, N, H/N](32, 128, 8, 768/8)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        # 调整维度，多头合并，尺寸为[B, S, H](32, 128, 768)
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        return context_layer`