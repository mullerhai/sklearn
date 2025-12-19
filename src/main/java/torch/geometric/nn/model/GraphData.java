package torch.geometric.nn.model;//package org.gnn.framework.data;

import org.bytedeco.pytorch.Tensor;

import java.util.HashMap;
import java.util.Map;

/**
 * 模仿 PyG 的 Data 类
 * 存储图的节点特征、边索引、标签等
 */
public class GraphData {
    public Tensor x;           // [num_nodes, num_features]
    public Tensor edgeIndex;   // [2, num_edges] LongTensor
    public Tensor edgeAttr;    // [num_edges, num_edge_features]
    public Tensor y;           // [num_nodes, *] or [1, *]

    // 允许动态扩展属性
    private Map<String, Tensor> otherProps = new HashMap<>();

    public GraphData(Tensor x, Tensor edgeIndex) {
        this.x = x;
        this.edgeIndex = edgeIndex;
    }

    public long numNodes() {
        return x.size(0);
    }

    public long numEdges() {
        return edgeIndex.size(1);
    }

    // 简单的工厂方法用于测试
    public static GraphData of(Tensor x, Tensor edgeIndex) {
        return new GraphData(x, edgeIndex);
    }
}