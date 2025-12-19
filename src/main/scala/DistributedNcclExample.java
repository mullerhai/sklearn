//import org.bytedeco.javacpp.PointerScope;
//import org.bytedeco.javacpp.chrono.Milliseconds;
//import org.bytedeco.javacpp.chrono.Seconds;
//import org.bytedeco.pytorch.*;
//import org.bytedeco.pytorch.nccl.ProcessGroupNCCL;
//
//import java.util.ArrayList;
//import java.util.List;
//
//import static org.bytedeco.pytorch.global.torch.*;
//import static org.bytedeco.pytorch.global.torch_cuda.device_count;
//
//
//public class DistributedNcclExample {
//
//
//    public static void main(String[] args) {
//
//        // Use PointerScope to automatically manage native memory (C++ pointers)
//
//        try (PointerScope scope = new PointerScope()) {
//
//
//            // -------------------------------------------------
//
//            // 1. Environment Configuration  "org.bytedeco.javacpp.logger.debug" system property to "true"
//            System.setProperty("org.bytedeco.javacpp.logger.debug", "true");
//
//            // -------------------------------------------------
//
//            // Typically passed via environment variables by `torchrun`
//
//            int rank = Integer.parseInt(System.getenv().getOrDefault("RANK", "0"));
//
//            int worldSize = Integer.parseInt(System.getenv().getOrDefault("WORLD_SIZE", "2"));
//
//            String masterAddr = System.getenv().getOrDefault("MASTER_ADDR", "127.0.0.1");
//
//            short masterPort = 29500;// Short.parseShort(System.getenv().getOrDefault("MASTER_PORT", "29500"));
//
////            Device pgDevice = new Device(torch.DeviceType.CUDA, (byte)0);
//            System.out.println("Starting Rank: " + rank + " / " + worldSize);
//
//
//            // -------------------------------------------------
//
//            // 2. Initialize TCP Store (Handshake)
//
//            // -------------------------------------------------
//
//            // Rank 0 acts as the server, others connect to it.
//
//            TCPStoreOptions storeOptions = new TCPStoreOptions();
//
//            storeOptions.port(masterPort);
//
//            storeOptions.isServer(rank == 0);
//
//
//            // Wait for all workers to connect
//
//            storeOptions.waitWorkers(true);
//
//
//            // Create the store
//
//            TCPStore store = new TCPStore(masterAddr, storeOptions);
//
//
//            // -------------------------------------------------
//
//            // 3. Configure ProcessGroupNCCL.Options
//
//            // -------------------------------------------------
//
//            // We configure specific NCCL hyperparameters here.
//////
//            ProcessGroupNCCL.Options ncclOptions =ProcessGroupNCCL.Options.create(true);
//            ncclOptions.timeout(new Milliseconds(new Seconds(30)));
//            ncclOptions.is_high_priority_stream(true);
//
//
//            // Set the timeout for operations (e.g., 30 seconds).
//
//            // Note: Implementation depends on specific JavaCPP version, often takes milliseconds or Duration.
//
//            // Using standard generic Options setter if specific typed setter isn't exposed directly.
//
//
//
//
//            // Set high priority stream (CUDA specific) to prioritize communication over computation
//
//
//            // -------------------------------------------------
//
//            // 4. Initialize ProcessGroupNCCL
//
//            // -------------------------------------------------
//
//            // Create the NCCL process group using the configured options and store.
//
//            // Note: The return type is typically the base 'ProcessGroup'.
//
//            ProcessGroupNCCL pg = new ProcessGroupNCCL(store, rank, worldSize, new ProcessGroupNCCL.Options(true));//, ncclOptions);
//
//
//            System.out.println("Rank " + rank + ": NCCL ProcessGroup initialized with custom options.");
//
//
//            // -------------------------------------------------
//
//            // 5. Setup CUDA Device
//
//            // -------------------------------------------------
//
//            // CRITICAL: NCCL *requires* tensors to be on the GPU.
//
//            // We verify CUDA availability first.
//
//            if (!cuda_is_available()) {
//
//                throw new RuntimeException("CUDA is not available. NCCL requires a GPU.");
//
//            }
//
//
//            // Map rank to local GPU index (e.g., Rank 0 -> GPU 0, Rank 1 -> GPU 1)
//
//            // In a real multi-node setup, this logic might differ (e.g., local_rank).
//
//            int localDeviceIndex = rank % device_count();
//
//            Device device = new Device(DeviceType.CUDA, (byte) localDeviceIndex);
//
//
//            System.out.println("Rank " + rank + " bound to GPU Device: " + localDeviceIndex);
//
//
//            // -------------------------------------------------
//
//            // 6. Define Model and Move to GPU
//
//            // -------------------------------------------------
//
//            SequentialImpl model = new SequentialImpl(new LinearImpl(10, 10));
//
//
//            // Move model parameters to CUDA.
//
//            // If parameters are on CPU, NCCL operations will fail or crash.
//
//            model.to(device,true);
//
//
//            // -------------------------------------------------
//
//            // 7. Training Simulation (Forward/Backward)
//
//            // -------------------------------------------------
//
//
//            // Generate dummy data on GPU
//
//            Tensor input = randn(new long[]{2, 10}).cuda();//.to(device);
//
//            Tensor target = randn(new long[]{2, 10}).cuda();//.to(device);
//
//
//            // Forward pass
//
//            Tensor output = model.forward(input);
//
//            Tensor loss = mse_loss(output, target);
//
//
//            System.out.println("Rank " + rank + " Local Loss: " + loss.item_float());
//
//
//            // Backward pass (Compute Gradients)
//
//            model.zero_grad(true);
//
//            loss.backward();
//
//
//            // -------------------------------------------------
//
//            // 8. Manual AllReduce (Gradient Synchronization)
//
//            // -------------------------------------------------
//
//
//            // Collect gradients from parameters
//
//            List<Tensor> gradients = new ArrayList<>();
//
//            var modelParam =  model.parameters();
//            var begin = modelParam.begin();
//            while(begin != modelParam.end()){
//                var param = begin.get();
//                if (param.grad().defined()) {
//
//                    gradients.add(param.grad());
//
//                }
////
////                begin = begin.next();
//            }
//
//
//            if (!gradients.isEmpty()) {
//
//                // Prepare input for AllReduce (Vector of Tensors)
//
//                TensorVector gradVector = new TensorVector(gradients.toArray(new Tensor[0]));
//
//
//                // Configure AllReduce options
//                var allreduceOptions = new AllreduceOptions();
//                var reduceOp = new ReduceOp(ReduceOp.RedOpType.SUM);
//                allreduceOptions.reduceOp(reduceOp);
//
////                AllreduceOptions allReduceOpts = new AllreduceOptions();
////
////                allReduceOpts.reduceOp(ReduceOp.RedOpType.SUM); // Sum gradients across all GPUs
//
//
//                // Execute AllReduce via NCCL
//
//                // The 'pg.allreduce' returns a 'Work' object (handle to the async operation)
//
//                Work work = pg.allreduce(gradVector, allreduceOptions);
//
//
//                // Wait for the async operation to complete (Blocking)
//
//                work._wait();
//
//
//                // Average the gradients (Sum / WorldSize)
//
//                // This is done in-place on the GPU
//
//                for (Tensor grad : gradients) {
//
//                    grad.div_(new Scalar((float) worldSize));
//
//                }
//
//            }
//
//
//            System.out.println("Rank " + rank + ": Gradients synchronized successfully via NCCL.");
//
//
//        } catch (Exception e) {
//
//            e.printStackTrace();
//
//        }
//
//    }
//
//}
//
//
