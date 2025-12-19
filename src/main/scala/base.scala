import java.io.*
import scala.collection.mutable
import scala.reflect.ClassTag
import scala.util.Random

// ==========================================
// 1. 基础框架 (Base Estimator & Serialization)
// ==========================================

/**
 * 所有转换器的基类，实现了序列化和文件存取功能
 */
trait BaseEstimator extends Serializable {
  /** 保存模型到磁盘 */
  def save(filePath: String): Unit = {
    val file = new File(filePath)
    if (file.getParentFile != null) file.getParentFile.mkdirs()
    val fos = new FileOutputStream(file)
    val oos = new ObjectOutputStream(fos)
    try {
      oos.writeObject(this)
      println(s"✅ [${this.getClass.getSimpleName}] 模型已保存至: $filePath")
    } finally {
      oos.close(); fos.close()
    }
  }
}

object ModelLoader {
  /** 从磁盘加载模型 */
  def load[T](filePath: String): T = {
    val fis = new FileInputStream(filePath)
    val ois = new ObjectInputStream(fis)
    try {
      val model = ois.readObject().asInstanceOf[T]
      println(s"✅ 模型已从 $filePath 加载")
      model
    } finally {
      ois.close(); fis.close()
    }
  }
}

/**
 * 检查模型是否已训练的工具
 */
trait CheckFitted {
  def isFitted: Boolean
  protected def checkFitted(): Unit = {
    if (!isFitted) throw new IllegalStateException(s"${this.getClass.getSimpleName} is not fitted yet.")
  }
}

// ==========================================
// 2. 数值缩放器 (Scalers)
// ==========================================

/**
 * MinMaxScaler: 将特征缩放到给定的最小值和最大值之间 (通常是 0-1)
 */
class MinMaxScaler(val featureRange: (Double, Double) = (0.0, 1.0)) extends BaseEstimator with CheckFitted {
  private var _min: Option[Array[Double]] = None
  private var _scale: Option[Array[Double]] = None
  private var _dataMin: Option[Array[Double]] = None
  private var _dataMax: Option[Array[Double]] = None

  override def isFitted: Boolean = _scale.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    if (X.isEmpty) return this
    val nFeatures = X(0).length

    // 计算每列的 min 和 max
    val minVals = Array.fill(nFeatures)(Double.MaxValue)
    val maxVals = Array.fill(nFeatures)(Double.MinValue)

    for (row <- X) {
      for (i <- 0 until nFeatures) {
        minVals(i) = math.min(minVals(i), row(i))
        maxVals(i) = math.max(maxVals(i), row(i))
      }
    }

    _dataMin = Some(minVals)
    _dataMax = Some(maxVals)

    val dataRange = maxVals.zip(minVals).map { case (max, min) => if (max == min) 1.0 else max - min }
    _scale = Some(dataRange.map(r => (featureRange._2 - featureRange._1) / r))
    _min = Some(minVals.zip(_scale.get).map { case (m, s) => featureRange._1 - m * s })
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val s = _scale.get
    val m = _min.get
    X.map { row =>
      row.zipWithIndex.map { case (x, i) => x * s(i) + m(i) }
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val s = _scale.get
    val m = _min.get
    X.map { row =>
      row.zipWithIndex.map { case (x, i) => (x - m(i)) / s(i) }
    }
  }
}

/**
 * StandardScaler: 移除均值并缩放到单位方差 (z-score)
 */
class StandardScaler(withMean: Boolean = true, withStd: Boolean = true) extends BaseEstimator with CheckFitted {
  private var _mean: Option[Array[Double]] = None
  private var _std: Option[Array[Double]] = None

  override def isFitted: Boolean = _mean.isDefined || _std.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    if (X.isEmpty) return this
    val nSamples = X.length
    val nFeatures = X(0).length

    // 计算均值
    val means = Array.fill(nFeatures)(0.0)
    for (row <- X; i <- 0 until nFeatures) means(i) += row(i)
    val meanVals = means.map(_ / nSamples)
    _mean = Some(meanVals)

    // 计算标准差
    val stds = Array.fill(nFeatures)(0.0)
    for (row <- X; i <- 0 until nFeatures) {
      stds(i) += math.pow(row(i) - meanVals(i), 2)
    }
    _std = Some(stds.map(v => math.sqrt(v / nSamples)))
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val m = _mean.get
    val s = _std.get

    X.map { row =>
      row.zipWithIndex.map { case (x, i) =>
        val meanPart = if (withMean) m(i) else 0.0
        val stdPart = if (withStd && s(i) != 0) s(i) else 1.0
        (x - meanPart) / stdPart
      }
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val m = _mean.get
    val s = _std.get

    X.map { row =>
      row.zipWithIndex.map { case (x, i) =>
        val stdPart = if (withStd) s(i) else 1.0
        val meanPart = if (withMean) m(i) else 0.0
        (x * stdPart) + meanPart
      }
    }
  }
}

/**
 * MaxAbsScaler: 缩放数据，使每个特征的绝对值最大为 1.0
 */
class MaxAbsScaler extends BaseEstimator with CheckFitted {
  private var _maxAbs: Option[Array[Double]] = None
  private var _scale: Option[Array[Double]] = None

  override def isFitted: Boolean = _scale.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    if (X.isEmpty) return this
    val nFeatures = X(0).length
    val maxAbs = Array.fill(nFeatures)(0.0)

    for (row <- X; i <- 0 until nFeatures) {
      maxAbs(i) = math.max(maxAbs(i), math.abs(row(i)))
    }
    _maxAbs = Some(maxAbs)
    _scale = Some(maxAbs.map(v => if (v == 0.0) 1.0 else v))
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val s = _scale.get
    X.map { row =>
      row.zipWithIndex.map { case (x, i) => x / s(i) }
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val s = _scale.get
    X.map { row => row.zipWithIndex.map { case(x, i) => x * s(i) } }
  }
}

// ==========================================
// 3. 编码与分类 (Encoders)
// ==========================================

/**
 * OneHotEncoder: 独热编码 (简化版，处理数值型分类特征，输出稠密数组)
 */
class OneHotEncoder(handleUnknown: String = "error") extends BaseEstimator with CheckFitted {
  // 存储每个特征列的唯一类别及其索引
  private var _categories: Option[Array[Map[Double, Int]]] = None
  private var _nValues: Option[Array[Int]] = None

  override def isFitted: Boolean = _categories.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nFeatures = X(0).length
    // 对每一列找出唯一值并排序
    val categories = (0 until nFeatures).map { colIdx =>
      val colValues = X.map(_(colIdx)).distinct.sorted
      colValues.zipWithIndex.toMap
    }.toArray

    _categories = Some(categories)
    _nValues = Some(categories.map(_.size))
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val cats = _categories.get
    val totalOutputDim = _nValues.get.sum

    X.map { row =>
      val outRow = Array.fill(totalOutputDim)(0.0)
      var currentOffset = 0

      for (i <- row.indices) {
        cats(i).get(row(i)) match {
          case Some(idx) => outRow(currentOffset + idx) = 1.0
          case None =>
            if (handleUnknown == "error") throw new NoSuchElementException(s"Unknown category ${row(i)} in column $i")
          // if "ignore", do nothing (all zeros for this feature)
        }
        currentOffset += _nValues.get(i)
      }
      outRow
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val cats = _categories.get
    val nVals = _nValues.get

    X.map { row =>
      var currentOffset = 0
      val restoredRow = new Array[Double](cats.length)

      for (i <- cats.indices) {
        // 在当前特征的切片中找到 1.0 的位置
        val featureLen = nVals(i)
        // 简单查找最大值索引
        var maxIdx = -1
        var maxVal = 0.0
        for (j <- 0 until featureLen) {
          if (row(currentOffset + j) > maxVal) {
            maxVal = row(currentOffset + j)
            maxIdx = j
          }
        }

        if (maxIdx != -1) {
          // 反查 Map: Value -> Key (效率较低，但这只是为了功能演示)
          restoredRow(i) = cats(i).find(_._2 == maxIdx).get._1
        }
        currentOffset += featureLen
      }
      restoredRow
    }
  }
}

// ==========================================
// 4. 数据清洗与辅助 (Imputer & Utils)
// ==========================================

/**
 * SimpleImputer: 缺失值填充 (支持 mean, median, constant)
 * 注意：这里假设 Double.NaN 为缺失值
 */
class SimpleImputer(strategy: String = "mean", fillValue: Double = 0.0) extends BaseEstimator with CheckFitted {
  private var _statistics: Option[Array[Double]] = None

  override def isFitted: Boolean = _statistics.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nFeatures = X(0).length
    val stats = new Array[Double](nFeatures)

    for (i <- 0 until nFeatures) {
      val colData = X.map(_(i)).filterNot(_.isNaN)

      stats(i) = strategy match {
        case "mean" => if (colData.isEmpty) 0.0 else colData.sum / colData.length
        case "median" =>
          if (colData.isEmpty) 0.0
          else {
            val sorted = colData.sorted
            if (sorted.length % 2 == 1) sorted(sorted.length / 2)
            else (sorted(sorted.length / 2 - 1) + sorted(sorted.length / 2)) / 2.0
          }
        case "constant" => fillValue
        case _ => throw new IllegalArgumentException(s"Unknown strategy: $strategy")
      }
    }
    _statistics = Some(stats)
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val stats = _statistics.get
    X.map { row =>
      row.zipWithIndex.map { case (v, i) =>
        if (v.isNaN) stats(i) else v
      }
    }
  }
}

/**
 * Binarizer: 根据阈值将数值二值化 (0 或 1)
 */
class Binarizer(threshold: Double = 0.0) extends BaseEstimator {
  // 无需 fit，是无状态转换器，但为了兼容性可以调用
  def fit(X: Array[Array[Double]]): this.type = this

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map(_.map(x => if (x > threshold) 1.0 else 0.0))
  }
}

/**
 * FunctionTransformer: 自定义函数转换 (注意：传入的函数必须可序列化)
 */
class FunctionTransformer(func: Array[Double] => Array[Double],
                          inverseFunc: (Array[Double] => Array[Double]) = null) extends BaseEstimator {
  def fit(X: Array[Array[Double]]): this.type = this

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map(func)
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    if (inverseFunc == null) throw new UnsupportedOperationException("Inverse function not defined")
    X.map(inverseFunc)
  }
}

// ==========================================
// 5. 降维 (PCA - Simplified)
// ==========================================

/**
 * PCA (简化版): 主成分分析
 * 注意：生产环境请使用 Spark MLLib 或 Breeze，此处为纯 Scala 演示核心逻辑 (基于协方差矩阵和特征分解的简化模拟)
 * 为了不引入庞大的线性代数库，这里只演示如何结构化该类，并实现简单的中心化逻辑。
 */
class PCA(nComponents: Int) extends BaseEstimator with CheckFitted {
  private var _mean: Option[Array[Double]] = None
  // 模拟存储主成分 (components_)
  private var _components: Option[Array[Array[Double]]] = None

  override def isFitted: Boolean = _mean.isDefined

  def fit(X: Array[Array[Double]]): this.type = {
    val nSamples = X.length
    val nFeatures = X(0).length

    // 1. 计算均值并中心化
    val means = Array.fill(nFeatures)(0.0)
    for (row <- X; i <- 0 until nFeatures) means(i) += row(i)
    val meanVals = means.map(_ / nSamples)
    _mean = Some(meanVals)

    val centered = X.map(row => row.zip(meanVals).map(_-_))

    // 2. 计算协方差矩阵 (简化)
    // 3. 特征值分解 (Eigen decomposition) - 这是一个极其复杂的数学过程
    // 在纯 Scala 无第三方库且不写数百行代码的情况下，很难实现鲁棒的 SVD。
    // 此处我们仅生成一个随机的正交矩阵来模拟 fit 过程，以便演示 pipeline 的连通性。
    // **实际使用请替换为 Breeze 的 PCA 实现**

    println("⚠️ 警告: 这是一个简化的 PCA 实现，仅用于演示 API 结构。请在生产环境使用 Spark/Breeze。")

    // 模拟：取前 nComponents 个特征作为主成分 (仅作演示)
    // 实际应为：Cov Matrix -> EigenVectors -> Top N Vectors
    val mockComponents = Array.ofDim[Double](nComponents, nFeatures)
    for(i <- 0 until nComponents) {
      mockComponents(i)(i % nFeatures) = 1.0 // 伪造的单位向量
    }
    _components = Some(mockComponents)

    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val m = _mean.get
    val comps = _components.get

    // X_centered dot Components.T
    X.map { row =>
      val centered = row.zip(m).map(_-_)
      comps.map { compVector =>
        // 点积
        centered.zip(compVector).map(x => x._1 * x._2).sum
      }
    }
  }

  def inverse_transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val m = _mean.get
    val comps = _components.get

    // X dot Components + Mean
    X.map { row =>
      val original = new Array[Double](m.length)
      for(i <- original.indices) {
        var sum = 0.0
        for(j <- row.indices) {
          sum += row(j) * comps(j)(i)
        }
        original(i) = sum + m(i)
      }
      original
    }
  }
}

// ==========================================
// 6. 测试主程序
// ==========================================
@main def demoAll(): Unit = {
  println("====== 1. MinMaxScaler torch.geometric.demo.Demo ======")
  val data = Array(Array(-1.0, 2.0), Array(-0.5, 6.0), Array(0.0, 10.0), Array(1.0, 18.0))
  val scaler = new MinMaxScaler()
  val scaled = scaler.fit(data).transform(data)
  println(s"MinMax Scaled: ${scaled.map(_.mkString(", ")).mkString(" | ")}")
  // 保存与加载测试
  scaler.save("models/minmax.bin")
  val loadedScaler = ModelLoader.load[MinMaxScaler]("models/minmax.bin")
  println(s"Restored Inverse: ${loadedScaler.inverse_transform(scaled).map(_.mkString(", ")).mkString(" | ")}")

  println("\n====== 2. StandardScaler torch.geometric.demo.Demo ======")
  val stdScaler = new StandardScaler()
  val stdData = stdScaler.fit(data).transform(data)
  println(s"Standard Scaled: ${stdData.map(_.mkString(", ")).mkString(" | ")}")


  println("\n====== 3. OneHotEncoder torch.geometric.demo.Demo ======")
  val catData = Array(Array(0.0, 1.0), Array(1.0, 0.0), Array(0.0, 2.0), Array(1.0, 1.0))
  val enc = new OneHotEncoder()
  val ohe = enc.fit(catData).transform(catData)
  println("OneHot Encoded Matrix:")
  ohe.foreach(row => println(row.mkString("[", ", ", "]")))
  println("Restored Categories:")
  enc.inverse_transform(ohe).foreach(row => println(row.mkString("[", ", ", "]")))

  println("\n====== 4. SimpleImputer torch.geometric.demo.Demo ======")
  val nanData = Array(Array(1.0, 2.0), Array(Double.NaN, 3.0), Array(7.0, 6.0))
  val imputer = new SimpleImputer(strategy = "mean")
  val imputed = imputer.fit(nanData).transform(nanData)
  println(s"Imputed Data: ${imputed.map(_.mkString(", ")).mkString(" | ")}")

  println("\n====== 5. PCA (Structure torch.geometric.demo.Demo) ======")
  val pca = new PCA(nComponents = 1)
  val pcaTrans = pca.fit(data).transform(data)
  println(s"PCA Transformed (Dim 2->1): ${pcaTrans.map(_.mkString(", ")).mkString(" | ")}")
  println(s"PCA Inverse: ${pca.inverse_transform(pcaTrans).map(_.mkString(", ")).mkString(" | ")}")
}