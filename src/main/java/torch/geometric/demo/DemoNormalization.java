package torch.geometric.demo;

import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.nn.norm.GraphNorm;
import torch.geometric.nn.norm.HeteroLayerNorm;
//import org.gnn.framework.norm.*;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

public class DemoNormalization {

    public static void main(String[] args) {
        System.out.println("=== Testing Normalization Layers ===");

        try (PointerScope scope = new PointerScope()) {
            testGraphNorm();
            testHeteroNorm();
        }
    }

    private static void testGraphNorm() {
        System.out.println("\n[Test 1] GraphNorm");

        long C = 4;
        // 构造数据: 2个图
        // Graph 0: 3 nodes
        // Graph 1: 2 nodes
        Tensor x = torch.tensor(new float[]{
                1, 2, 3, 4, // G0_N0
                2, 3, 4, 5, // G0_N1
                0, 1, 2, 3, // G0_N2

                10, 10, 10, 10, // G1_N0
                20, 20, 20, 20  // G1_N1
        }).reshape(5, 4);

        Tensor batch = torch.tensor(new long[]{0, 0, 0, 1, 1});

        GraphNorm gn = new GraphNorm(C);

        // Forward
        Tensor out = gn.forward(x, batch);

        System.out.println("Input X:\n" + x);
        System.out.println("Output (GraphNorm):\n" + out);

        // 验证 Graph 1 (最后两行)
        // Mean = 15, Std = 5 (approx)
        // (10 - 15) / 5 = -1
        // (20 - 15) / 5 = 1
        Tensor g1Out = out.slice(0, new LongOptional(3), new LongOptional(5), 1);
        System.out.println("Graph 1 Normalized (Expect close to -1 and 1):\n" + g1Out);
    }

    private static void testHeteroNorm() {
        System.out.println("\n[Test 2] torch.geometric.nn.norm.HeteroLayerNorm");

        // 配置异构图结构
        Map<String, Long> channels = new HashMap<>();
        channels.put("user", 4L);
        channels.put("item", 2L);

        // 构造数据
        Map<String, Tensor> xDict = new HashMap<>();
        xDict.put("user", torch.randn(new long[]{3, 4})); // 3 users, 4 feat
        xDict.put("item", torch.randn(new long[]{5, 2})); // 5 items, 2 feat

        // 初始化层
        HeteroLayerNorm heteroLN = new HeteroLayerNorm(channels);

        // Forward
        Map<String, Tensor> outDict = heteroLN.forward(xDict);

        for (String key : outDict.keySet()) {
            Tensor t = outDict.get(key);
            System.out.println("Type: " + key + ", Out Shape: " + Arrays.toString(t.shape()));

            // 简单验证 LayerNorm 效果: 均值应接近0，方差接近1 (dim=1)
            Tensor mean = t.mean(new long[]{1}, false,new ScalarTypeOptional());
            Tensor std = t.std(new long[]{1}, false, true);

            // 打印第一个节点的统计信息
            System.out.printf("  Node 0 Stats -> Mean: %.4f, Std: %.4f%n",
                    mean.select(0, 0).item().toFloat(),
                    std.select(0, 0).item().toFloat());
        }
    }
}