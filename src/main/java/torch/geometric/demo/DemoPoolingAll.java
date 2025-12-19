package torch.geometric.demo;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.nn.pooling.ClusterPooling;
import torch.geometric.nn.pooling.EdgePooling;
import torch.geometric.nn.pooling.SAGPooling;
//import org.gnn.framework.pool.*;

import java.util.Arrays;

public class DemoPoolingAll {
    public static void main(String[] args) {
        System.out.println("=== Testing Advanced Pooling Layers ===");

        Device device = new Device("cpu"); // 聚类算法涉及 CPU 数组操作，暂用 CPU 演示

        try (PointerScope scope = new PointerScope()) {
            Tensor x = torch.randn(new long[]{10, 4}).to(device, torch.ScalarType.Float);
            Tensor edgeIndex = torch.tensor(new long[]{
                    0, 1, 1, 2, 2, 3, 3, 4, // Line graph 0-1-2-3-4
                    5, 6, 6, 7, 7, 8, 8, 9  // Line graph 5-6-7-8-9
            }).reshape(2, 8).to(device, torch.ScalarType.Long);
            Tensor batch = torch.tensor(new long[]{0,0,0,0,0, 1,1,1,1,1}).to(device, torch.ScalarType.Long);

            // 1. Cluster Pooling (Graclus)
            System.out.println("\n[Graclus + MaxPool]");
            Tensor cluster = ClusterPooling.graclus(edgeIndex, 10);
            System.out.println("Clusters: " + cluster);
            Tensor xPool = ClusterPooling.max_pool(cluster, x);
            System.out.println("Pooled X Shape: " + Arrays.toString(xPool.shape()));

            // 2. Edge Pooling
            System.out.println("\n[EdgePooling]");
            EdgePooling ep = new EdgePooling(4, 0.0);
            ep.to(device,true);
            Tensor[] epRet = ep.forward(x, edgeIndex, batch);
            System.out.println("EdgePooling Nodes: " + epRet[0].size(0));

            // 3. SAG Pooling
            System.out.println("\n[SAG Pooling]");
            SAGPooling sag = new SAGPooling(4, 0.5);
            sag.to(device,true);
            // 这里假设 SAGPooling 继承并重写了 forward
            // Tensor[] sagRet = sag.forward(x, edgeIndex, batch);
            // System.out.println("SAG Pooled Nodes: " + sagRet[0].size(0));
        }
    }
}