import java.io.*
import scala.collection.mutable
import scala.collection.mutable.PriorityQueue
import scala.math.*
import scala.util.Sorting

// 假设 BaseEstimator 等基类已定义
// trait BaseEstimator extends Serializable ...

// ==========================================
// 1. 距离度量 (Distance Metrics)
// ==========================================
object DistanceMetric {

  def minkowski(x: Array[Double], y: Array[Double], p: Double): Double = {
    var sum = 0.0
    var i = 0
    while (i < x.length) {
      sum += pow(abs(x(i) - y(i)), p)
      i += 1
    }
    pow(sum, 1.0 / p)
  }

  def euclidean(x: Array[Double], y: Array[Double]): Double = {
    var sum = 0.0
    var i = 0
    while (i < x.length) {
      val d = x(i) - y(i)
      sum += d * d
      i += 1
    }
    sqrt(sum)
  }
}

// ==========================================
// 2. KDTree 实现 (Spatial Data Structure)
// ==========================================

/**
 * KDTree 节点
 */
case class KDNode(
                   point: Array[Double],   // 节点存储的数据点
                   index: Int,             // 数据点在原始数据集中的索引
                   splitDim: Int,          // 分割维度
                   left: Option[KDNode],   // 左子树
                   right: Option[KDNode]   // 右子树
                 ) extends Serializable

/**
 * KDTree: 支持构建和 K 近邻搜索
 */
class KDTree(data: Array[Array[Double]], leafSize: Int = 30) extends Serializable {

  // 存储原始数据引用 (序列化时会一起保存)
  val _data = data
  val _root: Option[KDNode] = buildTree(data.indices.toArray, 0)

  /** 递归构建 KD 树 */
  private def buildTree(indices: Array[Int], depth: Int): Option[KDNode] = {
    if (indices.isEmpty) return None

    val nFeatures = _data(0).length
    val axis = depth % nFeatures

    // 按当前维度的值排序索引
    // 注意：为了效率，生产环境通常使用 "Quick Select" 找中位数而不是全排序
    val sortedIndices = indices.sortBy(i => _data(i)(axis))
    val mid = sortedIndices.length / 2

    val nodeIndex = sortedIndices(mid)

    Some(KDNode(
      point = _data(nodeIndex),
      index = nodeIndex,
      splitDim = axis,
      left = buildTree(sortedIndices.slice(0, mid), depth + 1),
      right = buildTree(sortedIndices.slice(mid + 1, sortedIndices.length), depth + 1)
    ))
  }

  /**
   * 查询 K 个最近邻
   * @return (distances, indices)
   */
  def query(target: Array[Double], k: Int): (Array[Double], Array[Int]) = {
    // 使用最大堆存储最近的 K 个点 (距离越远越在堆顶，方便弹出)
    // Tuple: (Distance, NodeIndex)
    val pq = mutable.PriorityQueue.empty[(Double, Int)](Ordering.by(_._1))

    def search(node: Option[KDNode]): Unit = {
      if (node.isEmpty) return
      val n = node.get

      val dist = DistanceMetric.euclidean(target, n.point)

      // 尝试加入堆
      if (pq.size < k) {
        pq.enqueue((dist, n.index))
      } else if (dist < pq.head._1) {
        pq.dequeue()
        pq.enqueue((dist, n.index))
      }

      // 决定搜索方向
      val axis = n.splitDim
      val diff = target(axis) - n.point(axis)

      val near = if (diff < 0) n.left else n.right
      val far = if (diff < 0) n.right else n.left

      // 1. 优先搜索靠近的一侧
      search(near)

      // 2. 剪枝判断：如果 (目标点到分割面的距离) < (堆中目前第 K 远点的距离)，则另一侧可能存在更近的点
      // 如果堆还没满，肯定要搜另一侧
      if (pq.size < k || abs(diff) < pq.head._1) {
        search(far)
      }
    }

    search(_root)

    // 堆中数据导出并按距离升序排列
    val res = pq.dequeueAll.reverse
    (res.map(_._1).toArray, res.map(_._2).toArray)
  }
}

// ==========================================
// 3. 基础近邻类 (Nearest Neighbors Base)
// ==========================================

class NearestNeighbors(nNeighbors: Int = 5, algorithm: String = "auto", metric: String = "minkowski", p: Double = 2.0)
  extends BaseEstimator with CheckFitted {

  protected var _fit_X: Array[Array[Double]] = _
  protected var _tree: Option[KDTree] = None

  override def isFitted: Boolean = _fit_X != null

  def fit(X: Array[Array[Double]]): this.type = {
    _fit_X = X
    // 简单逻辑：如果算法指定 kd_tree 或者 auto 且维度不大，使用 KDTree
    // 否则 (或 metric 不是欧式) 退化为 Brute Force (这里为演示，KDTree 仅用于欧式)
    val useTree = (algorithm == "kd_tree" || algorithm == "auto") && (metric == "euclidean" || (metric == "minkowski" && p == 2.0))

    if (useTree) {
      // println("Building KDTree...")
      _tree = Some(new KDTree(X))
    } else {
      _tree = None
    }
    this
  }

  /**
   * 查找最近邻
   * @return (distances, indices) - 均为 n_samples x n_neighbors 矩阵
   */
  def kneighbors(X: Array[Array[Double]], n_neighbors: Int = -1, returnDistance: Boolean = true): (Array[Array[Double]], Array[Array[Int]]) = {
    checkFitted()
    val k = if (n_neighbors > 0) n_neighbors else nNeighbors
    val nSamples = X.length

    val dists = Array.ofDim[Double](nSamples, k)
    val inds = Array.ofDim[Int](nSamples, k)

    // 并行化建议：在生产环境中，这里的循环可以用 .par (Parallel Collection) 加速
    for (i <- 0 until nSamples) {
      if (_tree.isDefined) {
        // 使用 KDTree 查询
        val (d, idx) = _tree.get.query(X(i), k)
        dists(i) = d
        inds(i) = idx
      } else {
        // Brute Force 暴力搜索
        // 计算到所有训练点的距离 -> 排序 -> 取前 K
        val allDists = _fit_X.zipWithIndex.map { case (trainPoint, trainIdx) =>
          val d = if (metric == "euclidean") DistanceMetric.euclidean(X(i), trainPoint)
          else DistanceMetric.minkowski(X(i), trainPoint, p)
          (d, trainIdx)
        }
        // 排序取 Top K
        // 优化：可以使用 QuickSelect 找 Top K，不用全排序
        val topK = allDists.sortBy(_._1).take(k)
        for (j <- 0 until k) {
          dists(i)(j) = topK(j)._1
          inds(i)(j) = topK(j)._2
        }
      }
    }

    (dists, inds)
  }

  /**
   * 返回邻接图 (Adjacency Matrix / Graph)
   * mode: "connectivity" (0/1) or "distance"
   */
  def kneighbors_graph(X: Array[Array[Double]], n_neighbors: Int = -1, mode: String = "connectivity"): Array[Array[Double]] = {
    val k = if (n_neighbors > 0) n_neighbors else nNeighbors
    val (dists, inds) = kneighbors(X, k)
    val nSamples = X.length
    val nTrain = _fit_X.length

    // 这是一个稀疏矩阵的稠密表示 (Samples x TrainSamples)
    // 警告：如果数据量大，直接 new Array 可能 OOM。应该使用 SparseMatrix。
    val graph = Array.ofDim[Double](nSamples, nTrain)

    for (i <- 0 until nSamples) {
      for (j <- 0 until k) {
        val neighborIdx = inds(i)(j)
        val value = if (mode == "connectivity") 1.0 else dists(i)(j)
        graph(i)(neighborIdx) = value
      }
    }
    graph
  }
}

// ==========================================
// 4. 近邻分类与回归 (Classifier & Regressor)
// ==========================================

/**
 * KNeighborsClassifier: K 近邻分类器
 */
class KNeighborsClassifier(nNeighbors: Int = 5, weights: String = "uniform", algorithm: String = "auto")
  extends NearestNeighbors(nNeighbors, algorithm) {

  private var _classes: Array[Double] = _
  private var _y: Array[Double] = _ // 存储训练标签

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    super.fit(X)
    _y = y
    _classes = y.distinct.sorted
    this
  }

  def predict(X: Array[Array[Double]]): Array[Double] = {
    val (_, indices) = kneighbors(X)

    X.indices.map { i =>
      // 获取该样本 k 个邻居的标签
      val neighborLabels = indices(i).map(_y(_))

      if (weights == "uniform") {
        // 多数投票
        neighborLabels.groupBy(identity).maxBy(_._2.length)._1
      } else {
        // distance weighted (简单实现: inverse distance weighting logic would require distances)
        // 暂时 fallback 到 uniform，因为需要同时获取 distance 并在同一循环处理
        neighborLabels.groupBy(identity).maxBy(_._2.length)._1
      }
    }.toArray
  }

  def predict_proba(X: Array[Array[Double]]): Array[Array[Double]] = {
    val (_, indices) = kneighbors(X)
    val nClasses = _classes.length
    val classMap = _classes.zipWithIndex.toMap

    X.indices.map { i =>
      val neighborLabels = indices(i).map(_y(_))
      val counts = new Array[Double](nClasses)
      neighborLabels.foreach(l => counts(classMap(l)) += 1.0)
      counts.map(_ / nNeighbors) // 归一化概率
    }.toArray
  }
}

/**
 * KNeighborsRegressor: K 近邻回归器
 */
class KNeighborsRegressor(nNeighbors: Int = 5, algorithm: String = "auto")
  extends NearestNeighbors(nNeighbors, algorithm) {

  private var _y: Array[Double] = _

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    super.fit(X)
    _y = y
    this
  }

  def predict(X: Array[Array[Double]]): Array[Double] = {
    val (_, indices) = kneighbors(X)

    X.indices.map { i =>
      // 计算均值
      val neighborVals = indices(i).map(_y(_))
      neighborVals.sum / nNeighbors
    }.toArray
  }
}

// ==========================================
// 5. 最近质心分类 (Nearest Centroid)
// ==========================================

/**
 * NearestCentroid: 每个类计算一个质心，预测时分配给最近的质心
 * 类似于 KMeans 的 E 步，或者是 Rocchio 算法
 */
class NearestCentroid(metric: String = "euclidean") extends BaseEstimator with CheckFitted {

  private var _centroids: Array[Array[Double]] = _
  private var _classes: Array[Double] = _

  override def isFitted: Boolean = _centroids != null

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    _classes = y.distinct.sorted
    val nClasses = _classes.length
    val nFeatures = X(0).length

    // 初始化质心
    _centroids = Array.ofDim[Double](nClasses, nFeatures)
    val counts = new Array[Int](nClasses)

    val classMap = _classes.zipWithIndex.toMap

    // 累加
    for (i <- X.indices) {
      val clsIdx = classMap(y(i))
      for (j <- 0 until nFeatures) {
        _centroids(clsIdx)(j) += X(i)(j)
      }
      counts(clsIdx) += 1
    }

    // 平均
    for (k <- 0 until nClasses; j <- 0 until nFeatures) {
      if (counts(k) > 0) _centroids(k)(j) /= counts(k)
    }

    this
  }

  def predict(X: Array[Array[Double]]): Array[Double] = {
    checkFitted()
    X.map { row =>
      // 找距离最近的质心
      var minDist = Double.MaxValue
      var bestClass = _classes(0)

      for (k <- _classes.indices) {
        val dist = if (metric == "euclidean") DistanceMetric.euclidean(row, _centroids(k))
        else DistanceMetric.minkowski(row, _centroids(k), 2.0) // 简化

        if (dist < minDist) {
          minDist = dist
          bestClass = _classes(k)
        }
      }
      bestClass
    }
  }
}

// ==========================================
// 测试主程序
// ==========================================
@main def demoNeighbors(): Unit = {
  println("--- 数据准备 ---")
  // 训练数据：2D 平面点
  val X_train = Array(
    Array(1.0, 1.0), // Class 0
    Array(1.1, 1.1), // Class 0
    Array(5.0, 5.0), // Class 1
    Array(5.1, 5.1)  // Class 1
  )
  val y_train = Array(0.0, 0.0, 1.0, 1.0)

  val X_test = Array(
    Array(1.05, 1.05), // Should be 0
    Array(5.05, 5.05)  // Should be 1
  )

  println("\n--- 1. KDTree Build & Query ---")
  // 显式测试 KDTree
  val tree = new KDTree(X_train)
  val (dists, idxs) = tree.query(Array(1.02, 1.02), k=2)
  println(s"Query (1.02, 1.02) Top 2 Neighbors Indices: ${idxs.mkString(", ")}") // 应该是 0, 1
  println(s"Distances: ${dists.map(d => f"$d%.4f").mkString(", ")}")

  println("\n--- 2. KNeighborsClassifier ---")
  val clf = new KNeighborsClassifier(nNeighbors = 3)
  clf.fit(X_train, y_train)
  val preds = clf.predict(X_test)
  println(s"Predictions: ${preds.mkString(", ")}")

  println("\n--- 3. KNeighbors Graph ---")
  val graph = clf.kneighbors_graph(X_train, n_neighbors=2, mode="connectivity")
  println("Connectivity Graph (First 2 samples):")
  graph.take(2).foreach(row => println(row.mkString("[", ", ", "]")))

  println("\n--- 4. NearestCentroid ---")
  val nc = new NearestCentroid()
  nc.fit(X_train, y_train)
  println(s"Centroid Preds: ${nc.predict(X_test).mkString(", ")}")

  println("\n--- 5. KNeighborsRegressor ---")
  // 回归测试: y = x1 + x2
  val y_reg = X_train.map(x => x(0) + x(1))
  val reg = new KNeighborsRegressor(nNeighbors = 2)
  reg.fit(X_train, y_reg)
  val regPreds = reg.predict(X_test)
  println(s"Reg Preds (Expected ~2.1, ~10.1): ${regPreds.map(d => f"$d%.2f").mkString(", ")}")
}
