package torch.geometric.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.nn.GATConv;
import torch.geometric.nn.GCNConv;
import torch.geometric.nn.GraphConv;
import torch.geometric.nn.model.GraphData;

import java.util.Arrays;
//import org.gnn.framework.data.torch.geometric.nn.model.GraphData;
//import org.gnn.framework.layers.torch.geometric.nn.GCNConv;
//import org.gnn.framework.layers.torch.geometric.nn.GATConv;

public class Demo {


    public static void main(String[] args) {
        // 1. 构造假数据
        // 3个节点，2个特征
        Tensor x = torch.rand(3, 2);
        // 边: 0->1, 1->2, 2->0 (闭环)
        Tensor edgeIndex = torch.tensor(new long[]{
                0, 1, 2, // source
                1, 2, 0  // target
        }).reshape(2, 3);

        GraphData data = new GraphData(x, edgeIndex);

        System.out.println("--- Testing GCN ---");
        GCNConv gcn = new GCNConv(2, 4);
        Tensor outGCN = gcn.forward(data.x, data.edgeIndex);
        System.out.println("GCN Output Shape: " + java.util.Arrays.toString(outGCN.shape()));
        // Expected: [3, 4]

        System.out.println("--- Testing torch.geometric.nn.model.GAT ---");
        // 2 features in, 4 features out, 2 heads -> total output width 8
        GATConv gat = new GATConv(2, 4, 2);
        Tensor outGAT = gat.forward(data.x, data.edgeIndex);
        System.out.println("torch.geometric.nn.model.GAT Output Shape: " + java.util.Arrays.toString(outGAT.shape()));
//         Expected: [3, 8]

        // --- Test 3: torch.geometric.nn.GraphConv (New!) ---
        System.out.println("\n--- Testing torch.geometric.nn.GraphConv ---");
        // 输入2维 -> 输出4维
        GraphConv graphConv = new GraphConv(2, 4);
        Tensor outGraph = graphConv.forward(data.x, data.edgeIndex);

        System.out.println("torch.geometric.nn.GraphConv Output: " + Arrays.toString(outGraph.shape()));

        // 简单验证数值没崩
//        System.out.println("torch.geometric.nn.GraphConv First Row: " + outGraph.slice(0, 0, 1, 1));
    }
}
