package torch.geometric.aggr;//package org.gnn.framework.aggr;

import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.Tensor;

/**
 * PyG torch.geometric.aggr.Aggregation 基类
 * 所有聚合层必须实现 forward(x, index, dim_size)
 */
public abstract class Aggregation extends Module {

    public Aggregation() {
        super();
    }

    /**
     * @param x       节点特征 [NumNodes_in_Batch, Features] 或 边特征
     * @param index   索引 [NumNodes_in_Batch] (通常是 batch 向量或 edge_index 的 target)
     * @param dimSize 目标维度大小 (NumGraphs 或 NumNodes)
     * @return 聚合后的特征
     */
    public abstract Tensor forward(Tensor x, Tensor index, long dimSize);
}


//package org.gnn.framework.aggr;

//import org.bytedeco.pytorch.Tensor;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;

// 1. torch.geometric.aggr.SumAggregation
//public class torch.geometric.aggr.SumAggregation extends torch.geometric.aggr.Aggregation {
//    @Override
//    public Tensor forward(Tensor x, Tensor index, long dimSize) {
//        return torch.geometric.utils.AggrUtils.scatter(x, index, dimSize, "sum");
//    }
//}

// 2. torch.geometric.aggr.MeanAggregation
//public class torch.geometric.aggr.MeanAggregation extends torch.geometric.aggr.Aggregation {
//    @Override
//    public Tensor forward(Tensor x, Tensor index, long dimSize) {
//        return torch.geometric.utils.AggrUtils.scatter(x, index, dimSize, "mean");
//    }
//}

// 3. torch.geometric.aggr.MaxAggregation
//public class torch.geometric.aggr.MaxAggregation extends torch.geometric.aggr.Aggregation {
//    @Override
//    public Tensor forward(Tensor x, Tensor index, long dimSize) {
//        // 注意：Max聚合后如果某些节点没有邻居，结果是 -inf，通常需要用 fill_ 0 或者 handle empty
//        // PyG 的默认行为是 fill min value，这里保持 torch.geometric.utils.AggrUtils 的逻辑
//        return torch.geometric.utils.AggrUtils.scatter(x, index, dimSize, "max");
//    }
//}

// 4. torch.geometric.aggr.MinAggregation
//public class torch.geometric.aggr.MinAggregation extends torch.geometric.aggr.Aggregation {
//    @Override
//    public Tensor forward(Tensor x, Tensor index, long dimSize) {
//        return torch.geometric.utils.AggrUtils.scatter(x, index, dimSize, "min");
//    }
//}