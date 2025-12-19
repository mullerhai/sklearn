package torch.geometric.nn;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;

public class DenseGCNConv extends Module {
    private LinearImpl lin;
    private boolean improve; // Add self-loops 2 times?

    public DenseGCNConv(long inChannels, long outChannels, boolean improved) {
        this.improve = improved;
        this.lin = new LinearImpl(inChannels, outChannels);
        register_module("lin", lin);
    }

    /**
     * @param x   Node features [B, N, In]
     * @param adj Adjacency matrix [B, N, N]
     * @param mask Mask [B, N] (Optional, to mask out padding nodes)
     */
    public Tensor forward(Tensor x, Tensor adj, Tensor mask) {
        // 1. Normalize Adj
        // D^-0.5 * A * D^-0.5 (Usually pre-computed, but here we do it on fly)
        // Add Self Loops: A = A + I
        long N = x.size(1);
        Tensor eye = torch.eye(N, x.options()).unsqueeze(0); // [1, N, N]
        Tensor hatA = adj.add(eye);
        if (improve) hatA = hatA.add(eye); // +2I

        // Degree: sum(A, dim=2) -> [B, N]
        Tensor deg = hatA.sum(new long[]{2}, false, new ScalarTypeOptional());
        Tensor degInvSqrt = deg.pow(new Scalar(-0.5));
        degInvSqrt.masked_fill_(degInvSqrt.isinf(), new Scalar(0));

        // Norm = D^-0.5 @ A @ D^-0.5
        // Be careful with broadcasting: [B, N, 1] * [B, N, N] * [B, 1, N]
        Tensor normAdj = hatA.mul(degInvSqrt.unsqueeze(2)).mul(degInvSqrt.unsqueeze(1));

        // 2. Convolution: A @ X @ W
        // XW = lin(x) -> [B, N, Out]
        Tensor xW = lin.forward(x);

        // AXW = normAdj @ xW
        Tensor out = normAdj.matmul(xW);

        // 3. Masking
        if (mask != null) {
            out = out.mul(mask.unsqueeze(2).to(torch.ScalarType.Float));
        }

        return out;
    }
}