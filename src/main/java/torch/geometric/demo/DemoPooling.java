package torch.geometric.demo;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch_cuda;
import torch.geometric.nn.model.KNNIndex;
import torch.geometric.nn.model.L2KNNIndex;
import torch.geometric.nn.pooling.GlobalPooling;
import torch.geometric.nn.pooling.TopKPooling;
//import org.gnn.framework.pool.*;

import java.util.Arrays;

public class DemoPooling {

    public static void main(String[] args) {
        System.out.println("=== Testing Pooling Layers ===");

        Device device = torch_cuda.is_available() ? new Device("cuda") : new Device("cpu");

        try (PointerScope scope = new PointerScope()) {
            // Data Setup
            long N = 10;
            long D = 4;
            Tensor x = torch.randn(new long[]{N, D}).to(device, torch.ScalarType.Float);
            Tensor batch = torch.tensor(new long[]{0,0,0,0,1,1,1,1,1,1}).to(device, torch.ScalarType.Long); // 4 nodes in G0, 6 in G1

            // --- 1. Global Pooling ---
            System.out.println("\n[Global Pooling]");
            Tensor outAdd = GlobalPooling.global_add_pool(x, batch);
            System.out.println("Add Pool Shape: " + Arrays.toString(outAdd.shape())); // Expect [2, 4]

            // --- 2. KNN Index ---
            System.out.println("\n[KNN Index (L2)]");
            KNNIndex knn = new L2KNNIndex(3); // k=3
            Tensor[] searchRet = knn.search(x, null, batch, batch); // Search within same batch
            Tensor dist = searchRet[0];
            Tensor idx = searchRet[1];
            System.out.println("KNN Indices Shape: " + Arrays.toString(idx.shape())); // [10, 3]
            // Check self-loop (distance should be 0)
            System.out.println("First node dists (Expect first is 0): " + dist.select(0, 0));

            // --- 3. TopK Pooling ---
            System.out.println("\n[TopK Pooling]");
            // Construct simple edges: 0-1, 1-2, 2-3, 4-5
            Tensor edgeIndex = torch.tensor(new long[]{
                    0, 1, 2, 4,
                    1, 2, 3, 5
            }).reshape(2, 4).to(device, torch.ScalarType.Long);

            TopKPooling topk = new TopKPooling(D, 0.5); // Keep 50% = 5 nodes
            topk.to(device,true);

            Tensor[] poolRet = topk.forward(x, edgeIndex, batch);
            Tensor xNew = poolRet[0];
            Tensor edgeNew = poolRet[1];
            Tensor batchNew = poolRet[2];
            Tensor perm = poolRet[3];

            System.out.println("Original Nodes: " + N);
            System.out.println("Pooled Nodes: " + xNew.size(0)); // Should be 5
            System.out.println("Pooled Batch: " + batchNew);
            System.out.println("New EdgeIndex:\n" + edgeNew);
            // 验证边是否重连：如果节点 0 和 1 都被保留，且原来有边，则新 EdgeIndex 应包含 (newId0, newId1)
        }
    }
}
