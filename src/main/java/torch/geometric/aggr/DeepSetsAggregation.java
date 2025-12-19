package torch.geometric.aggr;//package org.gnn.framework.aggr;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import torch.geometric.utils.AggrUtils;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;

/**
 * DeepSets torch.geometric.aggr.Aggregation
 * 理论基石：Permutation Invariant 函数的通用逼近器
 */
public class DeepSetsAggregation extends Aggregation {
    private Module localMLP;  // psi: 处理每个节点特征
    private Module globalMLP; // rho: 处理聚合后的特征

    public DeepSetsAggregation(Module localMLP, Module globalMLP) {
        this.localMLP = localMLP;
        this.globalMLP = globalMLP;

        // 如果 MLP 为 null，视为 Identity
        if (localMLP != null) register_module("localMLP", localMLP);
        if (globalMLP != null) register_module("globalMLP", globalMLP);
    }

    @Override
    public Tensor forward(Tensor x, Tensor index, long dimSize) {
        // 1. Local MLP (psi)
        Tensor xTrans = x;
        if (localMLP != null) {
            // 需要 cast 为 forward 可用的类型，这里假设传入的是 SequentialImpl
            xTrans = ((SequentialImpl) localMLP).forward(x);
        }

        // 2. Sum torch.geometric.aggr.Aggregation (DeepSets 标准用 Sum)
        Tensor agg = AggrUtils.scatter(xTrans, index, dimSize, "sum");

        // 3. Global MLP (rho)
        if (globalMLP != null) {
            return ((SequentialImpl) globalMLP).forward(agg);
        }
        return agg;
    }
}