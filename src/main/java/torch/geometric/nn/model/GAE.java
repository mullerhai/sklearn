package torch.geometric.nn.model;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.nn.GCNConv;

public class GAE extends org.bytedeco.pytorch.Module {
    protected org.bytedeco.pytorch.Module encoder;
    protected InnerProductDecoder decoder;

    public GAE(org.bytedeco.pytorch.Module encoder) {
        this(encoder, new InnerProductDecoder());
    }

    public GAE(org.bytedeco.pytorch.Module encoder, InnerProductDecoder decoder) {
        super();
        this.encoder = encoder;
        this.decoder = decoder;
        register_module("encoder", encoder);
        register_module("decoder", decoder);
    }

    public Tensor encode(Tensor x, Tensor edgeIndex) {
        // 调用编码器（通常是 GCNConv 或 PNAConv）
        // 假设 encoder 有 forward(Tensor x, Tensor edgeIndex)
        return ((GCNConv)encoder).forward(x, edgeIndex);
    }

    public Tensor decode(Tensor z, Tensor edgeIndex, boolean sigmoid) {
        return decoder.forward(z, edgeIndex, sigmoid);
    }

    /**
     * 一比一还原 PyG recon_loss 逻辑
     */
    public Tensor recon_loss(Tensor z, Tensor posEdgeIndex, Tensor negEdgeIndex) {
        double EPS = 1e-15;

        // 正样本损失: -log(sigmoid(dot(z_i, z_j)))
        Tensor posPred = decode(z, posEdgeIndex, true);
        Tensor posLoss = posPred.add(new Scalar((float) EPS)).log().mean().neg();

        // 负样本损失: -log(1 - sigmoid(dot(z_i, z_j)))
        // 如果没有传入 negEdgeIndex，某些版本会进行随机负采样
        Tensor negPred = decode(z, negEdgeIndex, true);
        Tensor negLoss = torch.ones_like(negPred).subtract(negPred).add(new Scalar((float) EPS)).log().mean().neg();

        return posLoss.add(negLoss);
    }
}

// torch.geometric.nn.model.GAE
//public class GAE extends org.bytedeco.pytorch.Module {
//    protected org.bytedeco.pytorch.Module encoder;
//    protected InnerProductDecoder decoder;
//
//    public GAE(Module encoder) {
//        this.encoder = encoder;
//        this.decoder = new InnerProductDecoder();
//        register_module("encoder", encoder);
//    }
//
//    public Tensor encode(Tensor x, Tensor edgeIndex) {
//        // Cast or call specific method
//        // Assume encoder returns Z
//        // In Java, we might need an Interface 'Encoder'
//        return ((GCNConv)encoder).forward(x, edgeIndex);
//    }
//
//    public Tensor decode(Tensor z, Tensor edgeIndex) {
//        return decoder.forward(z, edgeIndex, true);
//    }
//
//    public Tensor reconLoss(Tensor z, Tensor posEdgeIndex, Tensor negEdgeIndex) {
//        // BCE Loss logic
//        return torch.tensor(0f); // Placeholder
//    }
//}