import java.io.*
import scala.collection.mutable.ArrayBuffer
import scala.math.*
import scala.util.Random

// 假设 BaseEstimator 和 CheckFitted 已经在之前的代码中定义
// 如果是独立文件，请取消下面几行的注释
/*
trait BaseEstimator extends Serializable {
  def save(path: String): Unit = { ... 实现同上 ... }
}
trait CheckFitted { def isFitted: Boolean; ... }
*/

// ==========================================
// 1. 统计学工具对象 (用于分位数和数学计算)
// ==========================================
object StatUtils {
  /** 计算分位数 (Percentile) */
  def percentile(data: Array[Double], p: Double): Double = {
    val sorted = data.sorted
    val pos = (sorted.length - 1) * p
    val lower = floor(pos).toInt
    val upper = ceil(pos).toInt
    if (lower == upper) sorted(lower)
    else {
      val weight = pos - lower
      sorted(lower) * (1 - weight) + sorted(upper) * weight
    }
  }

  /** 线性插值 */
  def interpolate(x: Double, x0: Double, x1: Double, y0: Double, y1: Double): Double = {
    if (x1 == x0) y0
    else y0 + (x - x0) * (y1 - y0) / (x1 - x0)
  }
}

// ==========================================
// 2. 异常值鲁棒缩放器 (RobustScaler)
// ==========================================
/**
 * RobustScaler: 使用中位数和四分位距 (IQR) 进行缩放，对异常值不敏感。
 * Formula: (x - median) / (q75 - q25)
 */
class RobustScaler(withCentering: Boolean = true, withScaling: Boolean = true,
                   quantileRange: (Double, Double) = (0.25, 0.75)) extends BaseEstimator with CheckFitted {

  private var _center: Option[Array[Double]] = None
  private var _scale: Option[Array[Double]] = None

  override def isFitted: Boolean = _center.isDefined || _scale.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nFeatures = X(0).length
    val medians = new Array[Double](nFeatures)
    val scales = new Array[Double](nFeatures)

    for (i <- 0 until nFeatures) {
      val colData = X.map(_(i))
      val qMin = StatUtils.percentile(colData, quantileRange._1)
      val qMax = StatUtils.percentile(colData, quantileRange._2)
      val median = StatUtils.percentile(colData, 0.5)

      medians(i) = median
      scales(i) = qMax - qMin
      // 防止除以0
      if (scales(i) == 0.0) scales(i) = 1.0
    }

    if (withCentering) _center = Some(medians)
    if (withScaling) _scale = Some(scales)
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    // 允许部分 fit (例如只 center 不 scale)
    val centers = _center.getOrElse(Array.fill(X(0).length)(0.0))
    val scales = _scale.getOrElse(Array.fill(X(0).length)(1.0))

    X.map { row =>
      row.zipWithIndex.map { case (x, i) =>
        (x - centers(i)) / scales(i)
      }
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    val centers = _center.getOrElse(Array.fill(X(0).length)(0.0))
    val scales = _scale.getOrElse(Array.fill(X(0).length)(1.0))

    X.map { row =>
      row.zipWithIndex.map { case (x, i) =>
        x * scales(i) + centers(i)
      }
    }
  }
}

// ==========================================
// 3. 辅助转换器 (AddDummy, Shuffler)
// ==========================================

/**
 * AddDummyFeature: 在数据开头添加一列常数 (通常是 1.0)，用于截距项
 */
class AddDummyFeature(value: Double = 1.0) extends BaseEstimator {
  def fit(X: Array[Array[Double]]): this.type = this

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map(row => value +: row)
  }

  // 简单的逆向：移除第一列
  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map(row => row.tail)
  }
}

/**
 * Shuffler: 随机打乱样本顺序 (注意：这会改变样本索引，无法简单逆向还原顺序除非记录索引)
 */
class Shuffler(seed: Long = 42L) extends BaseEstimator {
  def fit(X: Array[Array[Double]]): this.type = this

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    val rand = new Random(seed)
    val shuffled = ArrayBuffer(X: _*)
    // Fisher-Yates shuffle logic inside Scala's util
    rand.shuffle(shuffled).toArray
  }
}

// ==========================================
// 4. 范数归一化 (Normalizer)
// ==========================================

/**
 * Normalizer: 将每个样本(行)缩放到单位范数 (L1, L2, Max)
 * 注意：Normalizer 是基于行的，通常不可逆 (信息丢失)
 */
class Normalizer(norm: String = "l2") extends BaseEstimator {
  def fit(X: Array[Array[Double]]): this.type = this

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map { row =>
      val divisor = norm match {
        case "l1" => row.map(abs).sum
        case "l2" => sqrt(row.map(x => x*x).sum)
        case "max" => row.map(abs).max
        case _ => throw new IllegalArgumentException(s"Unknown norm: $norm")
      }

      if (divisor == 0.0) row else row.map(_ / divisor)
    }
  }
}

// ==========================================
// 5. 核中心化 (KernelCenterer)
// ==========================================

/**
 * KernelCenterer: 集中核矩阵。等价于在特征空间中减去均值。
 * 适用于 PCA 之前的 Kernel Matrix 处理。
 */
class KernelCenterer extends BaseEstimator with CheckFitted {
  private var _K_fit_rows: Option[Array[Double]] = None // 每一列的均值
  private var _K_fit_all: Double = 0.0 // 整体均值

  override def isFitted: Boolean = _K_fit_rows.isDefined

  def fit(K: Array[Array[Double]]): this.type = {
    val nSamples = K.length
    val nFeatures = K(0).length // 对于核矩阵，这也是 nSamples

    val colMeans = new Array[Double](nFeatures)
    var totalSum = 0.0

    for (j <- 0 until nFeatures) {
      var colSum = 0.0
      for (i <- 0 until nSamples) colSum += K(i)(j)
      colMeans(j) = colSum / nSamples
      totalSum += colSum
    }

    _K_fit_rows = Some(colMeans)
    _K_fit_all = totalSum / (nSamples * nSamples)
    this
  }

  def transform(K: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val kFitRows = _K_fit_rows.get
    val kFitAll = _K_fit_all
    val nSamplesTest = K.length

    // K_centered = K - 1_N K - K 1_N + 1_N K 1_N
    // 这里实现的是 transform(K_test)，逻辑略复杂
    // 假设 K 是训练集的核矩阵，这里简化为对自身的转换 (fit_transform logic)
    // 真正的 KernelCenterer transform 涉及到 K_test (m x n_train)

    val nTrain = kFitRows.length
    val K_centered = Array.ofDim[Double](nSamplesTest, nTrain)

    for (i <- 0 until nSamplesTest) {
      // 计算当前行的均值
      val rowSum = K(i).sum
      val rowMean = rowSum / nTrain

      for (j <- 0 until nTrain) {
        // K_ij - RowMean_i - ColMean_j + GlobalMean
        K_centered(i)(j) = K(i)(j) - rowMean - kFitRows(j) + kFitAll
      }
    }
    K_centered
  }
}

// ==========================================
// 6. 离散化 (KBinsDiscretizer)
// ==========================================

/**
 * KBinsDiscretizer: 将连续数据分箱。
 * strategy: "uniform" (等宽), "quantile" (等频)
 * encode: "ordinal" (返回整数索引 0, 1, 2...)
 */
class KBinsDiscretizer(nBins: Int = 5, strategy: String = "quantile") extends BaseEstimator with CheckFitted {
  // 存储每个特征的分箱边界 (n_features x n_bins+1)
  private var _binEdges: Option[Array[Array[Double]]] = None

  override def isFitted: Boolean = _binEdges.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nFeatures = X(0).length
    val edges = new Array[Array[Double]](nFeatures)

    for (i <- 0 until nFeatures) {
      val colData = X.map(_(i))
      edges(i) = strategy match {
        case "uniform" =>
          val min = colData.min
          val max = colData.max
          val width = (max - min) / nBins
          (0 to nBins).map(b => min + b * width).toArray
        case "quantile" =>
          (0 to nBins).map(b => StatUtils.percentile(colData, b.toDouble / nBins)).toArray
        case _ => throw new IllegalArgumentException(s"Unknown strategy: $strategy")
      }
    }
    _binEdges = Some(edges)
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val edges = _binEdges.get

    X.map { row =>
      row.zipWithIndex.map { case (x, i) =>
        val bins = edges(i)
        // 查找 x 落在哪个区间. Binary search could be faster but linear is fine for small nBins
        var binIdx = 0
        while (binIdx < nBins && x >= bins(binIdx + 1)) {
          binIdx += 1
        }
        // 处理边界 case (最大值可能溢出 binIdx)
        math.min(binIdx, nBins - 1).toDouble
      }
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val edges = _binEdges.get
    // 逆向变换返回分箱的中心点
    X.map { row =>
      row.zipWithIndex.map { case (binIdx, i) =>
        val idx = binIdx.toInt
        val bins = edges(i)
        if (idx >= 0 && idx < nBins) (bins(idx) + bins(idx+1)) / 2.0
        else 0.0 // Error or boundary
      }
    }
  }
}

// ==========================================
// 7. 高级变换 (Quantile & Power)
// ==========================================

/**
 * QuantileTransformer: 将特征转换为均匀分布或正态分布。
 * 实现说明：简化版，使用 Rank 映射到 Uniform [0, 1]。
 * 如果 outputDistribution="normal"，则对 Uniform 结果应用 Inverse Error Function (erfinv)。
 */
class QuantileTransformer(nQuantiles: Int = 1000, outputDistribution: String = "uniform") extends BaseEstimator with CheckFitted {

  // 存储每个特征的分位数点
  private var _quantiles: Option[Array[Array[Double]]] = None

  override def isFitted: Boolean = _quantiles.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nSamples = X.length
    val nFeatures = X(0).length
    val effectiveNQuantiles = math.min(nQuantiles, nSamples)

    val learnedQuantiles = new Array[Array[Double]](nFeatures)

    for (i <- 0 until nFeatures) {
      val colData = X.map(_(i)).sorted // 必须排序
      // 采样 effectiveNQuantiles 个点
      val step = (nSamples - 1).toDouble / (effectiveNQuantiles - 1)
      val qCol = (0 until effectiveNQuantiles).map { k =>
        val idx = k * step
        // 简单插值取值
        val lower = floor(idx).toInt
        val upper = ceil(idx).toInt
        if (lower == upper) colData(lower)
        else colData(lower) * (1 - (idx-lower)) + colData(upper) * (idx-lower)
      }.toArray
      learnedQuantiles(i) = qCol
    }

    _quantiles = Some(learnedQuantiles)
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val qs = _quantiles.get

    X.map { row =>
      row.zipWithIndex.map { case (x, i) =>
        val qCol = qs(i)
        // 1. 查找 x 在 qCol 中的 Rank (插值) -> 得到 [0, 1] 的值
        val cdf = calculateCDF(x, qCol)

        // 2. 如果需要 Normal 分布，应用 probit function (inverse CDF of normal)
        if (outputDistribution == "normal") {
          // 这里使用近似实现 probit
          // 为防止 infinity，将 cdf 限制在 [1e-7, 1-1e-7]
          val clipped = math.max(1e-7, math.min(1.0 - 1e-7, cdf))
          StatsMath.probit(clipped)
        } else {
          cdf
        }
      }
    }
  }

  // 简单的二分查找插值计算 CDF
  private def calculateCDF(x: Double, quantiles: Array[Double]): Double = {
    val n = quantiles.length
    if (x <= quantiles.head) return 0.0
    if (x >= quantiles.last) return 1.0

    // Binary Search to find lower bound
    var low = 0
    var high = n - 1
    while (low < high - 1) {
      val mid = (low + high) / 2
      if (quantiles(mid) <= x) low = mid else high = mid
    }

    // Interpolate between low and high
    val y0 = low.toDouble / (n - 1)
    val y1 = high.toDouble / (n - 1)
    StatUtils.interpolate(x, quantiles(low), quantiles(high), y0, y1)
  }
}

/**
 * PowerTransformer: Box-Cox 或 Yeo-Johnson 变换。
 * 这里实现 Box-Cox (要求数据 > 0)。
 * method="box-cox"
 */
class PowerTransformer(method: String = "box-cox", standardize: Boolean = true) extends BaseEstimator with CheckFitted {

  private var _lambdas: Option[Array[Double]] = None
  private var _scaler: Option[StandardScaler] = None // 内部使用 StandardScaler

  override def isFitted: Boolean = _lambdas.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nFeatures = X(0).length
    val lambdas = new Array[Double](nFeatures)

    // 简化：这里不实现 Brent's method 搜索最优 lambda，而是采用 Grid Search
    // 或者简单地为演示默认 lambda=0.5 (平方根) 或 0.0 (Log)
    // 在真实场景中，这里需要最大化对数似然函数

    println(s"🤖 Info: 开始为 $nFeatures 个特征搜索最优 Lambda (Grid Search)...")

    for (i <- 0 until nFeatures) {
      val col = X.map(_(i))
      if (method == "box-cox" && col.exists(_ <= 0)) {
        throw new IllegalArgumentException("Box-Cox requires strictly positive data.")
      }

      // 简单网格搜索: -2.0 到 2.0，步长 0.1
      var bestLambda = 1.0
      var maxLogLikelihood = Double.NegativeInfinity

      val candidates = (-20 to 20).map(_ / 10.0)

      for (l <- candidates) {
        val transformed = col.map(v => boxCox(v, l))
        // 计算 log likelihood (简化版: -N/2 * log(variance) + (l-1)*sum(log(x)))
        val variance = calculateVariance(transformed)
        if (variance > 0) {
          val logSum = col.map(math.log).sum
          val likelihood = -col.length/2.0 * math.log(variance) + (l - 1) * logSum
          if (likelihood > maxLogLikelihood) {
            maxLogLikelihood = likelihood
            bestLambda = l
          }
        }
      }
      lambdas(i) = bestLambda
    }

    _lambdas = Some(lambdas)

    if (standardize) {
      // 预先转换数据以训练 scaler
      val transformedX = _transform_internal(X, lambdas)
      val scaler = new StandardScaler()
      scaler.fit(transformedX)
      _scaler = Some(scaler)
    }

    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val lambdas = _lambdas.get
    var X_trans = _transform_internal(X, lambdas)

    if (standardize && _scaler.isDefined) {
      X_trans = _scaler.get.transform(X_trans)
    }
    X_trans
  }

  private def _transform_internal(X: Array[Array[Double]], lambdas: Array[Double]): Array[Array[Double]] = {
    X.map { row =>
      row.zipWithIndex.map { case (x, i) => boxCox(x, lambdas(i)) }
    }
  }

  // Box-Cox 公式
  private def boxCox(x: Double, l: Double): Double = {
    if (abs(l) < 1e-9) math.log(x)
    else (math.pow(x, l) - 1) / l
  }

  // 逆向 Box-Cox
  private def inverseBoxCox(y: Double, l: Double): Double = {
    if (abs(l) < 1e-9) math.exp(y)
    else math.pow(y * l + 1, 1.0 / l)
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    var X_curr = X

    // 1. 如果有 Standardize，先逆向 scaler
    if (standardize && _scaler.isDefined) {
      X_curr = _scaler.get.inverse_transform(X_curr)
    }

    // 2. 逆向 Box-Cox
    val lambdas = _lambdas.get
    X_curr.map { row =>
      row.zipWithIndex.map { case (y, i) => inverseBoxCox(y, lambdas(i)) }
    }
  }

  private def calculateVariance(data: Array[Double]): Double = {
    val mean = data.sum / data.length
    data.map(x => math.pow(x - mean, 2)).sum / data.length
  }
}

// 伴生对象提供简单的 BoxCox 调用
object PowerTransformer {
  def boxcox(x: Double, l: Double): Double = {
    if (abs(l) < 1e-9) math.log(x) else (math.pow(x, l) - 1) / l
  }
}

// ==========================================
// 8. 全局 Scale 函数包装 (类似 sklearn.preprocessing.scale)
// ==========================================
object Preprocessing {
  /** * 快速标准化数据 (wrapper around StandardScaler)
   * 注意：这不会保存模型状态，仅用于一次性转换
   */
  def scale(X: Array[Array[Double]], withMean: Boolean = true, withStd: Boolean = true): Array[Array[Double]] = {
    val scaler = new StandardScaler(withMean, withStd)
    scaler.fit(X).transform(X)
  }
}

// ==========================================
// 9. 辅助数学 (Inverse Error Function approx)
// ==========================================
object StatsMath {
  /**
   * Probit function (Inverse CDF of Standard Normal Distribution)
   * Beasley-Springer-Moro approximation of the inverse normal CDF
   * 这是一个高精度的近似实现
   */
  def probit(p: Double): Double = {
    if (p <= 0 || p >= 1) throw new IllegalArgumentException("p must be between 0 and 1")

    val a0 = 2.50662823884; val a1 = -18.61500062529; val a2 = 41.39119773534; val a3 = -25.44106049637
    val b0 = -8.47351093090; val b1 = 23.08336743743; val b2 = -21.06224101826; val b3 = 3.13082909833
    val c0 = 0.3374754822726147; val c1 = 0.9761690190917186; val c2 = 0.1607979714918209
    val c3 = 0.0276438810333863; val c4 = 0.0038405729373609; val c5 = 0.0003951896511919
    val c6 = 0.0000321767881768; val c7 = 0.0000002888167364; val c8 = 0.0000003960315187

    val y = p - 0.5
    if (math.abs(y) < 0.42) {
      val r = y * y
      y * (((a3 * r + a2) * r + a1) * r + a0) / (((b3 * r + b2) * r + b1) * r + b0 + 1.0)
    } else {
      val r = if (p < 0.5) p else 1.0 - p
      val r_log = math.log(-math.log(r))
      val x = c0 + r_log * (c1 + r_log * (c2 + r_log * (c3 + r_log * (c4 + r_log * (c5 + r_log * (c6 + r_log * (c7 + r_log * c8)))))))
      if (p < 0.5) -x else x
    }
  }
}

// ==========================================
// 10. 测试主程序
// ==========================================
@main def demoAdvanced(): Unit = {
  println("====== RobustScaler torch.geometric.demo.Demo ======")
  // 数据包含离群点 100.0
  val data = Array(Array(1.0), Array(2.0), Array(3.0), Array(100.0))
  val rs = new RobustScaler()
  val rsRes = rs.fit(data).transform(data)
  println(s"Robust Scaled: ${rsRes.map(_.mkString).mkString(", ")}") // 100 应该被显著缩放但仍保留相对大小

  println("\n====== KBinsDiscretizer torch.geometric.demo.Demo ======")
  val kbins = new KBinsDiscretizer(nBins = 3, strategy = "uniform")
  val binRes = kbins.fit(data).transform(data)
  println(s"Binned (indices): ${binRes.map(_.mkString).mkString(", ")}")
  println(s"Inverse Bin Centers: ${kbins.inverse_transform(binRes).map(_.mkString).mkString(", ")}")

  println("\n====== PowerTransformer (Box-Cox) torch.geometric.demo.Demo ======")
  // Box-Cox 需要正数
  val expData = Array(Array(1.0), Array(10.0), Array(100.0), Array(1000.0))
  val pt = new PowerTransformer(method = "box-cox")
  // 这里会自动搜索 lambda，应该是接近 0 (log transform)
  val ptRes = pt.fit(expData).transform(expData)
  println(s"Box-Cox Transformed: ${ptRes.map(r => f"${r(0)}%.4f").mkString(", ")}")
  // 验证逆向
  val invPt = pt.inverse_transform(ptRes)
  println(s"Restored: ${invPt.map(r => f"${r(0)}%.1f").mkString(", ")}")

  println("\n====== QuantileTransformer (Normal) torch.geometric.demo.Demo ======")
  val qData = Array.fill(100)(Array(Random.nextDouble() * 100)) // 随机均匀分布
  val qt = new QuantileTransformer(outputDistribution = "normal")
  val qtRes = qt.fit(qData).transform(Array(Array(10.0), Array(50.0), Array(90.0)))
  println(s"Quantile Normal Mapped (10, 50, 90): ${qtRes.map(r => f"${r(0)}%.4f").mkString(", ")}")

  println("\n====== Serialization Check ======")
  val path = "models/power_transformer.bin"
  pt.save(path)
  // 模拟加载
  // 注意：实际运行时需要确保 ModelLoader 在同一 classpath
  // val loaded = ModelLoader.load[PowerTransformer](path)
  // println("Loaded successfully.")
}