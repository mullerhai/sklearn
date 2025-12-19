package torch.geometric.nn;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

public class Functional {

    /**
     * BRO: Batch Representation Orthogonality penalty
     * 迫使特征维度之间去相关 (Disentanglement)。
     * Loss = || M^T M - I || (Frobenius Norm)
     * M: Normalized Batch Features [Batch, Dim]
     */
    public static Tensor bro_penalty(Tensor x) {
        long N = x.size(0);
        long D = x.size(1);

        // 1. Normalize columns (features) to have unit norm
        // dim=0
        var opt = new NormalizeFuncOptions();
        opt.p().put(2);
        opt.dim().put(0);
        Tensor xNorm = torch.normalize(x, opt);

        // 2. Compute Correlation Matrix: M^T M -> [D, D]
        Tensor corr = xNorm.t().matmul(xNorm);

        // 3. Identity Matrix
        Tensor eye = torch.eye(D, x.options());

        // 4. Frobenius Norm
        return corr.sub(eye).norm();
    }

    /**
     * Gini Coefficient
     * 衡量稀疏性 (0 = complete equality/dense, 1 = complete inequality/sparse)
     * 公式: G = (2 * sum(i * x_sorted_i)) / (n * sum(x_i)) - (n + 1)/n
     */
    public static Tensor gini(Tensor x) {
        // x: [N] (Flattened positive values)
        // Ensure x is positive
        Tensor xAbs = x.abs().add(new Scalar(1e-6)); // avoid div 0
        long n = x.size(0);

        // 1. Sort
        Tensor xSorted = torch.sort(xAbs).get0();  //get value  ????

        // 2. Indices: 1, 2, ..., n
        Tensor index = torch.arange(new Scalar(1),new Scalar( n + 1), x.options());

        // 3. Numerator: 2 * sum(i * x_i)
        Tensor num = index.mul(xSorted).sum().mul(new Scalar(2.0));

        // 4. Denominator: n * sum(x_i)
        Tensor den = xSorted.sum().mul(new Scalar((double)n));

        // 5. Result
        return num.div(den).sub(new Scalar((double)(n + 1) / n));
    }
}