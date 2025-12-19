package torch.geometric.nn.model;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
import torch.geometric.nn.GCNConv;
import torch.geometric.utils.AggrUtils;

public class NeuralFingerprint extends Module {
    private ModuleListImpl convs;
    private ModuleListImpl writeouts; // Readout layers
    private long fingerprintDim;

    public NeuralFingerprint(long inChannels, long hiddenChannels, long fingerprintDim, int numLayers) {
        this.fingerprintDim = fingerprintDim;
        this.convs = new ModuleListImpl();
        this.writeouts = new ModuleListImpl();

        for (int i = 0; i < numLayers; i++) {
            long dim = (i==0) ? inChannels : hiddenChannels;
            // Simplified GCN update: H = sigma(H @ W + A @ H @ W)
            // Here we assume standard torch.geometric.nn.GCNConv
            convs.register_module(String.valueOf(i), new GCNConv(dim, hiddenChannels));

            // Writeout: H -> Fingerprint Bit Score
            // Mapping to fingerprint space
            LinearImpl out = new LinearImpl(dim, fingerprintDim);
            writeouts.register_module(String.valueOf(i), out);
        }
    }

    public Tensor forward(Tensor x, Tensor edgeIndex, Tensor batch) {
        long batchSize = (batch == null) ? 1 : batch.max().item().toLong() + 1;
        Tensor fingerprint = torch.zeros(new long[]{batchSize, fingerprintDim}, x.options());

        // Neural FP Iteration
        for (int i = 0; i < convs.size(); i++) {
            // 1. Writeout (Update Fingerprint)
            // i-th layer representation
            LinearImpl writer = (LinearImpl) writeouts.get(String.valueOf(i));
            Tensor score = writer.forward(x).softmax(1); // Softmax over bits

            // Sum over atoms in a molecule
            Tensor graphScore = AggrUtils.scatter(score, batch, batchSize, "sum");
            fingerprint = fingerprint.add(graphScore);

            // 2. Update Atom Features
            GCNConv conv = (GCNConv) convs.get(String.valueOf(i));
            x = conv.forward(x, edgeIndex).relu();
        }

        return fingerprint;
    }
}
