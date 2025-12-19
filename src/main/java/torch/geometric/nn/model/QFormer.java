package torch.geometric.nn.model;//package org.gnn.framework.attention;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;

/**
 * Q-Former (Querying Transformer) Component
 * 使用一组可学习的 Queries 去 "查询" 输入特征 X。
 * 结构: Cross-Attention(Q=Queries, K=X, V=X)
 */
public class QFormer extends Module {
    private Tensor queryTokens; // Learnable Queries [NumQueries, Dim] Parameter
    private MultiheadAttentionImpl crossAttn;
    private LinearImpl ffn1, ffn2;
    private LayerNormImpl ln1, ln2, ln3;

    public QFormer(long dim, long numHeads, long numQueries) {
        super();

        // Learnable Queries
        // 初始化: Normal distribution
        this.queryTokens = new Tensor(torch.randn(new long[]{numQueries, dim})); //Parameter
        register_parameter("queryTokens", queryTokens);

        // Cross Attention
        // batch_first=true
        this.crossAttn = new MultiheadAttentionImpl(dim, numHeads); // JavaCPP 默认可能不是 batch_first，需注意
        // 注意：LibTorch 的 MultiheadAttentionImpl 构造函数签名可能随版本变化
        // 这里假设标准构造，forward 时手动调整维度

        // FFN
        this.ffn1 = new LinearImpl(dim, dim * 4);
        this.ffn2 = new LinearImpl(dim * 4, dim);

//        var opts = new LayerNormOptions();
        
        this.ln1 = new LayerNormImpl(new LongVector(dim));
        this.ln2 = new LayerNormImpl(new LongVector(dim));

        register_module("crossAttn", crossAttn);
        register_module("ffn1", ffn1);
        register_module("ffn2", ffn2);
        register_module("ln1", ln1);
        register_module("ln2", ln2);
    }

    public Tensor forward(Tensor x) {
        // x: [BatchNodes, Dim] (通常 torch.geometric.nn.model.QFormer 作用于 Batch 后的全图或子图)
        // 我们假设 dimSize 1 是 Batch 维度，或者我们对全图做单一查询

        // 为了适配 MHA 的输入 [Seq, Batch, Dim]，我们需要增加维度
        // 假设 x 是单张大图 [N, D] -> [N, 1, D]
        long N = x.size(0);
        Tensor mem = x.unsqueeze(1);

        // Queries: [NumQ, D] -> [NumQ, 1, D]
        long nQ = queryTokens.size(0);
        Tensor tgt = queryTokens.unsqueeze(1);

        // 1. Cross Attention
        // forward(query, key, value)
        // Tuple: (output, weights)
        var mhaOut = crossAttn.forward(tgt, mem, mem);
        Tensor attnOut = mhaOut.get0(); // [NumQ, 1, D]

        // Residual + Norm
        Tensor h = ln1.forward(tgt.add(attnOut));

        // 2. FFN
        Tensor ffnOut = ffn2.forward(torch.relu(ffn1.forward(h)));
        Tensor out = ln2.forward(h.add(ffnOut));

        // Return: [NumQ, D] (压缩后的图表示)
        return out.squeeze(1);
    }
}