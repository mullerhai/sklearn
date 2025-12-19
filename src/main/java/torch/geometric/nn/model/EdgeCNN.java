package torch.geometric.nn.model;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
import torch.geometric.nn.EdgeConv;
import static torch.geometric.nn.pooling.ClusterPooling.*;
public class EdgeCNN extends Module {
    private EdgeConv conv1, conv2;
    private LinearImpl classifier;
    private int k;

    public EdgeCNN(long inChannels, long outChannels, int k) {
        this.k = k;
        // torch.geometric.nn.EdgeConv 内部 MLP: 2*In -> 64
        this.conv1 = new EdgeConv(inChannels, 64);
        this.conv2 = new EdgeConv(64, outChannels);

        register_module("conv1", conv1);
        register_module("conv2", conv2);
    }

    public Tensor forward(Tensor x, Tensor batch) {
        // Layer 1: Dynamic Graph -> Conv
        Tensor edgeIndex1 = knn_graph(x, k, batch);
        Tensor x1 = conv1.forward(x, edgeIndex1).relu();

        // Layer 2: Dynamic Graph on new features -> Conv
        Tensor edgeIndex2 = knn_graph(x1, k, batch);
        Tensor x2 = conv2.forward(x1, edgeIndex2).relu();

        // Global Max Pooling (Readout)
        // 假设 PointOps.max_pool 或 GlobalPooling 可用
        // return global_max_pool(x2, batch);
        return x2; // 返回节点特征用于分割，或池化后用于分类
    }
}