package torch.geometric.nn;//package org.gnn.framework.layers;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
//import org.gnn.framework.nn.torch.geometric.nn.MessagePassing;
//import java.lang.reflect.Parameter;


public class GINConv extends MessagePassing {
    private Module mlp; // 传入外部定义的 MLP (SequentialImpl)
    private Tensor eps;

    public GINConv(Module mlp, boolean trainEps) {
        super("add");
        this.mlp = mlp;
        register_module("mlp", mlp);

        // 使用 new Scalar 初始化 Tensor
        this.eps = torch.zeros(new long[]{1}, new TensorOptions());
        if (trainEps) {
            register_parameter("eps", eps);
        }
    }

    public Tensor forward(Tensor x, Tensor edgeIndex) {
        Tensor out = propagate(edgeIndex, x); // sum(neighbors)

        // 计算 (1 + eps)
        // 关键点：数值 1.0 必须用 new Scalar(1.0)
        Tensor one = torch.full(new long[]{1}, new Scalar(1.0), x.options());
        Tensor factor = one.add(eps);

        // out = out + (1+eps)*x
        Tensor self = x.mul(factor);
        out = out.add(self);

        // 注意：JavaCPP 中 Module 的 forward 通常需要转换类型，
        // 这里假设 mlp 是 LinearImpl 或 SequentialImpl，直接调 forward 可能需要 cast
        // 为了通用，建议 mlp.asModule().forward(out) (取决于具体版本API)
        // 这里演示核心逻辑
        return mlp.asSequential().forward(out);
    }
}