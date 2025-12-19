package torch.geometric.nn;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
public class DenseGATConv extends Module {
    private LinearImpl lin;
    private Tensor attSrc, attDst; // a_src, a_dst Parameter
    private long heads;
    private long outChannels;

    public DenseGATConv(long inChannels, long outChannels, long heads) {
        this.heads = heads;
        this.outChannels = outChannels;

        // W: In -> Heads * Out
        this.lin = new LinearImpl(inChannels, heads * outChannels);

        // Attention Vector: [1, Heads, Out]
        this.attSrc = torch.randn(new long[]{1, heads, outChannels}); // new Parameter(
        this.attDst = torch.randn(new long[]{1, heads, outChannels}); // new Parameter(

        register_module("lin", lin);
        register_parameter("attSrc", attSrc);
        register_parameter("attDst", attDst);
    }

    public Tensor forward(Tensor x, Tensor adj) {
        long B = x.size(0);
        long N = x.size(1);

        // 1. Projection: [B, N, H * C] -> [B, N, H, C]
        Tensor xFeat = lin.forward(x).view(B, N, heads, outChannels);

        // 2. Compute Attention Logits
        // alpha_src = (x * attSrc).sum(-1) -> [B, N, H]
        Tensor alphaSrc = xFeat.mul(attSrc).sum(new long[]{3}, false, new ScalarTypeOptional());
        Tensor alphaDst = xFeat.mul(attDst).sum(new long[]{3}, false, new ScalarTypeOptional());

        // Logits[i, j] = alpha_src[i] + alpha_dst[j]
        // [B, N, 1, H] + [B, 1, N, H] -> [B, N, N, H]
        Tensor logits = alphaSrc.unsqueeze(2).add(alphaDst.unsqueeze(1));
        logits = torch.leaky_relu(logits, new Scalar(0.2));

        // 3. Mask with Adjacency (Force A_ij=0 to -inf)
        // Adj: [B, N, N] -> [B, N, N, 1]
        Tensor mask = adj.unsqueeze(3).eq(new Scalar(0));
        logits.masked_fill_(mask, new Scalar(Float.NEGATIVE_INFINITY));

        // 4. Softmax -> Attention Weights
        Tensor alpha = torch.softmax(logits, 2); // dim 2 is neighbors (j)

        // 5. Aggregate
        // Out = sum_j ( alpha_ij * x_j )
        // Alpha: [B, N, N, H]
        // X: [B, N, H, C] -> [B, 1, N, H, C]
        // Alpha -> [B, N, N, H, 1]
        // Product -> [B, N, N, H, C] -> sum(dim=2) -> [B, N, H, C]

        // Einsum is easier: 'bnhj, bnjhc -> bnhc'? No JavaCPP einsum easy to use.
        // Use matmul per head: 
        // Permute Alpha: [B, H, N, N]
        // Permute X: [B, H, N, C]
        // Matmul: [B, H, N, N] @ [B, H, N, C] -> [B, H, N, C]

        Tensor alphaPerm = alpha.permute(0, 3, 1, 2);
        Tensor xPerm = xFeat.permute(0, 3, 1, 2);
        Tensor out = alphaPerm.matmul(xPerm);

        // 6. Concat Heads: [B, N, H * C]
        return out.permute(0, 2, 1, 3).reshape(B, N, heads * outChannels);
    }
}