//import java.io._
//import scala.math._
//
//// 假设 BaseEstimator 在之前已定义
//// trait BaseEstimator extends Serializable ...
//
//// ==========================================
//// 1. 核心定义 (Kernel Abstract Base)
//// ==========================================
//
///**
// * 所有核函数的基类
// */
//abstract class Kernel extends BaseEstimator {
//  /**
//   * 计算核矩阵 K(X, Y)
//   * @param X 特征矩阵 A (n_samples_X, n_features)
//   * @param Y 特征矩阵 B (n_samples_Y, n_features)。如果为 null，则计算 K(X, X)
//   * @return 核矩阵 (n_samples_X, n_samples_Y)
//   */
//  def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]]
//
//  /**
//   * 仅计算对角线元素 K(X, X) 的对角线
//   * 用于高斯过程的方差预测，比计算整个矩阵要快
//   */
//  def diag(X: Array[Array[Double]]): Array[Double]
//
//  /** * 获取超参数 (用于打印或优化) 
//   */
//  def hyperParameters: Map[String, Double]
//}
//
//// ==========================================
//// 2. 辅助数学工具 (KernelUtils)
//// ==========================================
//object KernelUtils {
//  /** 计算两个向量的欧氏距离平方 */
//  def sqDist(v1: Array[Double], v2: Array[Double]): Double = {
//    var sum = 0.0
//    var i = 0
//    while (i < v1.length) {
//      val d = v1(i) - v2(i)
//      sum += d * d
//      i += 1
//    }
//    sum
//  }
//
//  /** 计算两个向量的点积 */
//  def dot(v1: Array[Double], v2: Array[Double]): Double = {
//    var sum = 0.0
//    var i = 0
//    while (i < v1.length) {
//      sum += v1(i) * v2(i)
//      i += 1
//    }
//    sum
//  }
//}
//
//// ==========================================
//// 3. 具体核函数实现
//// ==========================================
//
///**
// * ConstantKernel: 常数核
// * k(x, y) = constant_value
// * 用于缩放其他核函数的幅度
// */
//class ConstantKernel(constantValue: Double = 1.0, constantValueBounds: (Double, Double) = (1e-5, 1e5)) extends Kernel {
//
//  override def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]] = {
//    val nA = X.length
//    val nB = if (Y == null) X.length else Y.length
//    // 返回全为 constantValue 的矩阵
//    Array.fill(nA, nB)(constantValue)
//  }
//
//  override def diag(X: Array[Array[Double]]): Array[Double] = {
//    Array.fill(X.length)(constantValue)
//  }
//
//  override def hyperParameters: Map[String, Double] = Map("constant_value" -> constantValue)
//}
//
///**
// * WhiteKernel: 白噪声核
// * k(x, y) = noise_level if x == y else 0
// * 通常作为加法项用于解释数据中的噪声
// */
//class WhiteKernel(noiseLevel: Double = 1.0, noiseLevelBounds: (Double, Double) = (1e-5, 1e5)) extends Kernel {
//
//  override def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]] = {
//    val nA = X.length
//
//    // 情况 1: Y 为 null (即 K(X, X))，这是唯一会有非零值的情况
//    if (Y == null) {
//      val res = Array.ofDim[Double](nA, nA)
//      for (i <- 0 until nA) res(i)(i) = noiseLevel
//      res
//    } else {
//      // 情况 2: K(X, Y)
//      // 在 Sklearn 定义中，如果 X 和 Y 不是同一个对象，WhiteKernel 假设独立噪声，协方差为 0
//      val nB = Y.length
//      // 简单判断引用是否相同，或者通过内容判断（太慢）。
//      // 严格来说，WhiteKernel 只在自相关时生效。交叉相关为0。
//      if (X eq Y) {
//        val res = Array.ofDim[Double](nA, nA)
//        for (i <- 0 until nA) res(i)(i) = noiseLevel
//        res
//      } else {
//        Array.ofDim[Double](nA, nB) // 全 0 矩阵
//      }
//    }
//  }
//
//  override def diag(X: Array[Array[Double]]): Array[Double] = {
//    Array.fill(X.length)(noiseLevel)
//  }
//
//  override def hyperParameters: Map[String, Double] = Map("noise_level" -> noiseLevel)
//}
//
///**
// * RBF (Radial Basis Function) / Squared Exponential Kernel
// * k(x, y) = exp( - ||x - y||^2 / (2 * l^2) )
// * l = length_scale
// */
//class RBF(lengthScale: Double = 1.0, lengthScaleBounds: (Double, Double) = (1e-5, 1e5)) extends Kernel {
//
//  override def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]] = {
//    val targetY = if (Y == null) X else Y
//    val nA = X.length
//    val nB = targetY.length
//    val res = Array.ofDim[Double](nA, nB)
//
//    // 预计算 1 / (2 * l^2)
//    val gamma = 1.0 / (2.0 * lengthScale * lengthScale)
//
//    for (i <- 0 until nA) {
//      for (j <- 0 until nB) {
//        // 如果是对称矩阵且只算上三角 (优化点)，这里简化为全算
//        val distSq = KernelUtils.sqDist(X(i), targetY(j))
//        res(i)(j) = exp(-gamma * distSq)
//      }
//    }
//    res
//  }
//
//  override def diag(X: Array[Array[Double]]): Array[Double] = {
//    // RBF 核的对角线一定是 1.0 (因为 dist(x,x)=0, exp(0)=1)
//    Array.fill(X.length)(1.0)
//  }
//
//  override def hyperParameters: Map[String, Double] = Map("length_scale" -> lengthScale)
//}
//
//
//
///**
// * DotProduct: 点积核
// * k(x, y) = x . y + sigma_0 ^ 2
// * sigma_0: inhomogeneity (非均匀项)
// */
//class DotProduct(sigma0: Double = 1.0, sigma0Bounds: (Double, Double) = (1e-5, 1e5)) extends Kernel {
//
//  override def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]] = {
//    val targetY = if (Y == null) X else Y
//    val nA = X.length
//    val nB = targetY.length
//    val res = Array.ofDim[Double](nA, nB)
//
//    val bias = sigma0 * sigma0
//
//    for (i <- 0 until nA) {
//      for (j <- 0 until nB) {
//        res(i)(j) = KernelUtils.dot(X(i), targetY(j)) + bias
//      }
//    }
//    res
//  }
//
//  override def diag(X: Array[Array[Double]]): Array[Double] = {
//    val bias = sigma0 * sigma0
//    X.map(row => KernelUtils.dot(row, row) + bias)
//  }
//
//  override def hyperParameters: Map[String, Double] = Map("sigma_0" -> sigma0)
//}
//
//// ==========================================
//// 4. 核函数组合操作 (Sum & Product) - 可选扩展
//// ==========================================
//// Sklearn 允许 kernel = RBF() + WhiteKernel()
//// 这里实现简单的 SumKernel 包装器作为演示
//
//class SumKernel(k1: Kernel, k2: Kernel) extends Kernel {
//  def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]] = {
//    val m1 = k1(X, Y)
//    val m2 = k2(X, Y)
//    // Element-wise sum
//    for(i <- m1.indices; j <- m1(0).indices) m1(i)(j) += m2(i)(j)
//    m1
//  }
//
//  def diag(X: Array[Array[Double]]): Array[Double] = {
//    val d1 = k1.diag(X)
//    val d2 = k2.diag(X)
//    d1.zip(d2).map(_ + _)
//  }
//
//  def hyperParameters: Map[String, Double] = k1.hyperParameters ++ k2.hyperParameters
//}
//
//class ProductKernel(k1: Kernel, k2: Kernel) extends Kernel {
//  def apply(X: Array[Array[Double]], Y: Array[Array[Double]] = null): Array[Array[Double]] = {
//    val m1 = k1(X, Y)
//    val m2 = k2(X, Y)
//    // Element-wise product
//    for(i <- m1.indices; j <- m1(0).indices) m1(i)(j) *= m2(i)(j)
//    m1
//  }
//
//  def diag(X: Array[Array[Double]]): Array[Double] = {
//    val d1 = k1.diag(X)
//    val d2 = k2.diag(X)
//    d1.zip(d2).map(_ * _)
//  }
//
//  def hyperParameters: Map[String, Double] = k1.hyperParameters ++ k2.hyperParameters
//}
//
//// 语法糖：允许使用 + 和 * 操作符
//extension (k1: Kernel) {
//  def +(k2: Kernel): SumKernel = new SumKernel(k1, k2)
//  def *(k2: Kernel): ProductKernel = new ProductKernel(k1, k2)
//}
//
//// ==========================================
//// 测试主程序
//// ==========================================
//@main def demoKernels(): Unit = {
//  println("--- 数据准备 ---")
//  // 3个样本，2个特征
//  val X = Array(
//    Array(1.0, 2.0),
//    Array(2.0, 2.0),
//    Array(1.0, 3.0)
//  )
//
//  println(s"样本数量: ${X.length}, 特征: ${X(0).length}")
//
//  println("\n--- 1. RBF Kernel (l=1.0) ---")
//  val rbf = new RBF(lengthScale = 1.0)
//  val K_rbf = rbf(X) // K(X, X)
//  println("协方差矩阵 K(X, X):")
//  K_rbf.foreach(row => println(row.map(v => f"$v%.4f").mkString("[", ", ", "]")))
//  // 预期：对角线为 1.0。
//  // X(0) vs X(1): distSq = 1^2 + 0 = 1. k = exp(-1/2) ≈ 0.6065
//
//  println("\n--- 2. White Kernel (noise=0.5) ---")
//  val white = new WhiteKernel(noiseLevel = 0.5)
//  val K_white = white(X)
//  K_white.foreach(row => println(row.map(v => f"$v%.4f").mkString("[", ", ", "]")))
//  // 预期：对角线 0.5，其余 0.0
//
//  println("\n--- 3. Kernel Composition (RBF + White) ---")
//  val composite = rbf + white
//  val K_comp = composite(X)
//  println("RBF + White:")
//  K_comp.foreach(row => println(row.map(v => f"$v%.4f").mkString("[", ", ", "]")))
//  // 预期：对角线 1.5 (1.0+0.5)，非对角线与 RBF 相同
//
//  println("\n--- 4. DotProduct Kernel (sigma=0) ---")
//  // sigma=0 => 纯线性核 k(x,y) = x.y
//  val dot = new DotProduct(sigma0 = 0.0)
//  val K_dot = dot(X)
//  println("DotProduct:")
//  K_dot.foreach(row => println(row.map(v => f"$v%.4f").mkString("[", ", ", "]")))
//  // X(0).X(0) = 1*1 + 2*2 = 5
//  // X(0).X(1) = 1*2 + 2*2 = 6
//
//  println("\n--- 5. Diag Optimization Check ---")
//  val diagRBF = rbf.diag(X)
//  println(s"RBF Diag: ${diagRBF.mkString(", ")}")
//
//  println("\n--- 6. Serialization ---")
//  // 验证序列化
//  val bos = new ByteArrayOutputStream()
//  val oos = new ObjectOutputStream(bos)
//  oos.writeObject(composite)
//  oos.close()
//  println(s"Serialized Composite Kernel Size: ${bos.toByteArray.length} bytes")
//}