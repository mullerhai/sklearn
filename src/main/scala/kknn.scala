import java.io.*
import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.math.*
import scala.util.Random

// ==========================================
// 1. 基础组件 (Distance & KDTree Upgrade)
// ==========================================

object ClusterUtils {
  def euclideanSq(a: Array[Double], b: Array[Double]): Double = {
    var sum = 0.0
    var i = 0
    while (i < a.length) {
      val d = a(i) - b(i)
      sum += d * d
      i += 1
    }
    sum
  }

  def euclidean(a: Array[Double], b: Array[Double]): Double = sqrt(euclideanSq(a, b))
}

/**
 * 升级版 KDTree: 增加了 queryRadius 方法，用于 DBSCAN
 */
class KDTreeV2(data: Array[Array[Double]]) extends Serializable {
  case class Node(point: Array[Double], idx: Int, axis: Int, left: Option[Node], right: Option[Node])

  private val _root = build(data.indices.toArray, 0)

  private def build(indices: Array[Int], depth: Int): Option[Node] = {
    if (indices.isEmpty) return None
    val axis = depth % data(0).length
    val sorted = indices.sortBy(i => data(i)(axis))
    val mid = sorted.length / 2
    val idx = sorted(mid)
    Some(Node(data(idx), idx, axis,
      build(sorted.slice(0, mid), depth + 1),
      build(sorted.slice(mid + 1, sorted.length), depth + 1)
    ))
  }

  /**
   * 范围查询: 找到距离 target 小于 radius 的所有点
   * @return Array of indices
   */
  def queryRadius(target: Array[Double], radius: Double): Array[Int] = {
    val res = ArrayBuffer[Int]()
    val rSq = radius * radius

    def search(node: Option[Node]): Unit = {
      if (node.isEmpty) return
      val n = node.get

      // 1. 检查当前点
      if (ClusterUtils.euclideanSq(target, n.point) <= rSq) {
        res += n.idx
      }

      // 2. 剪枝逻辑
      val axis = n.axis
      val diff = target(axis) - n.point(axis)

      // 只有当目标点到分割面的距离 < radius 时，才需要搜索另一侧
      val near = if (diff < 0) n.left else n.right
      val far = if (diff < 0) n.right else n.left

      search(near) // 总是搜索近的一侧

      if (diff * diff < rSq) {
        search(far)
      }
    }
    search(_root)
    res.toArray
  }
}

// ==========================================
// 2. KMeans 聚类
// ==========================================

/**
 * KMeans: K-均值聚类
 * 实现方式: Lloyd's Algorithm
 * init: "random" (这里简化实现，未实现 k-means++)
 */
class KMeans(nClusters: Int = 8, maxIter: Int = 300, tol: Double = 1e-4, randomState: Long = 42L)
  extends Serializable {

  // 训练后的属性
  var cluster_centers_ : Array[Array[Double]] = _
  var labels_ : Array[Int] = _
  var inertia_ : Double = 0.0 // 簇内平方和

  def fit(X: Array[Array[Double]]): this.type = {
    val nSamples = X.length
    val nFeatures = X(0).length
    val rand = new Random(randomState)

    // 1. 初始化质心 (随机选择 K 个点)
    // 更好的做法是 KMeans++，这里为了代码简洁使用 Random
    val distinctIndices = rand.shuffle((0 until nSamples).toList).take(nClusters).toArray
    cluster_centers_ = distinctIndices.map(i => X(i).clone())

    labels_ = new Array[Int](nSamples)

    var converged = false
    var iter = 0

    while (!converged && iter < maxIter) {
      val oldCenters = cluster_centers_.map(_.clone())
      inertia_ = 0.0
      val counts = new Array[Int](nClusters)
      val newCenters = Array.fill(nClusters, nFeatures)(0.0)

      // 2. E-Step: 分配样本到最近的质心
      for (i <- 0 until nSamples) {
        var minDist = Double.MaxValue
        var bestK = -1

        for (k <- 0 until nClusters) {
          val dist = ClusterUtils.euclideanSq(X(i), cluster_centers_(k))
          if (dist < minDist) {
            minDist = dist
            bestK = k
          }
        }
        labels_(i) = bestK
        inertia_ += minDist

        // 累加用于计算新质心
        counts(bestK) += 1
        for (j <- 0 until nFeatures) {
          newCenters(bestK)(j) += X(i)(j)
        }
      }

      // 3. M-Step: 更新质心
      var maxShift = 0.0
      for (k <- 0 until nClusters) {
        if (counts(k) > 0) {
          for (j <- 0 until nFeatures) {
            newCenters(k)(j) /= counts(k)
          }
          cluster_centers_(k) = newCenters(k)
        } else {
          // 处理空簇: 随机重置该质心到一个数据点 (可选优化)
          // 这里简单保持原位
        }

        val shift = ClusterUtils.euclideanSq(oldCenters(k), cluster_centers_(k))
        maxShift = math.max(maxShift, shift)
      }

      if (maxShift < tol) converged = true
      iter += 1
    }

    println(s"KMeans converged at iteration $iter with inertia $inertia_")
    this
  }

  def predict(X: Array[Array[Double]]): Array[Int] = {
    X.map { row =>
      var minDist = Double.MaxValue
      var bestK = -1
      for (k <- 0 until nClusters) {
        val dist = ClusterUtils.euclideanSq(row, cluster_centers_(k))
        if (dist < minDist) {
          minDist = dist
          bestK = k
        }
      }
      bestK
    }
  }
}

// ==========================================
// 3. DBSCAN 聚类
// ==========================================

/**
 * DBSCAN: Density-Based Spatial Clustering of Applications with Noise
 * 核心思想：如果一个点的 eps 半径内包含至少 minSamples 个点，则该点为核心点，并由此扩展簇。
 * 标签: -1 表示噪声 (Noise)
 */
class DBSCAN(eps: Double = 0.5, minSamples: Int = 5) extends Serializable {

  var labels_ : Array[Int] = _
  var core_sample_indices_ : Array[Int] = _ // 核心点索引

  /**
   * 训练并返回标签
   * DBSCAN 是直推式算法(Transductive)，通常没有独立的 predict 方法，fit_predict 是主要用法。
   */
  def fit(X: Array[Array[Double]]): this.type = {
    val nSamples = X.length
    labels_ = Array.fill(nSamples)(0) // 0: 未访问, >0: 簇ID, -1: 噪声

    // 1. 构建 KDTree 加速范围查询
    // 对于高维数据，Brute Force 可能更快，这里假设维度适中
    val tree = new KDTreeV2(X)

    var clusterIdx = 0
    val visited = new Array[Boolean](nSamples)
    val coreSamples = ArrayBuffer[Int]()

    for (i <- 0 until nSamples) {
      if (!visited(i)) {
        visited(i) = true

        // 查找邻居
        val neighbors = tree.queryRadius(X(i), eps)

        if (neighbors.length < minSamples) {
          // 暂时标记为噪声 (后续可能被边界点修正)
          labels_(i) = -1
        } else {
          // 发现新簇
          clusterIdx += 1
          labels_(i) = clusterIdx
          coreSamples += i

          // 扩展簇 (Expand Cluster)
          expandCluster(X, tree, neighbors, clusterIdx, visited, labels_)
        }
      }
    }

    // 调整标签格式以符合 sklearn 标准: cluster 从 0 开始，噪声为 -1
    // 当前实现: 噪声 -1, cluster 1, 2, 3...
    // 我们将 cluster id 减 1，使其变成 0, 1, 2...
    for(i <- labels_.indices) {
      if(labels_(i) > 0) labels_(i) -= 1
    }

    core_sample_indices_ = coreSamples.toArray
    this
  }

  /**
   * 迭代式扩展簇 (避免递归溢出)
   */
  private def expandCluster(
                             X: Array[Array[Double]],
                             tree: KDTreeV2,
                             initialNeighbors: Array[Int],
                             clusterId: Int,
                             visited: Array[Boolean],
                             labels: Array[Int]): Unit = {

    val seeds = mutable.Queue[Int]()
    initialNeighbors.foreach(seeds.enqueue(_))

    while (seeds.nonEmpty) {
      val currIdx = seeds.dequeue()

      // 如果之前被标为噪声，现在变为边界点
      if (labels(currIdx) == -1) {
        labels(currIdx) = clusterId
      }

      if (!visited(currIdx)) {
        visited(currIdx) = true
        labels(currIdx) = clusterId

        val currNeighbors = tree.queryRadius(X(currIdx), eps)

        // 如果当前点也是核心点，将其邻居加入队列继续扩展
        if (currNeighbors.length >= minSamples) {
          currNeighbors.foreach(seeds.enqueue(_))
        }
      }
    }
  }
}

// ==========================================
// 测试主程序
// ==========================================
@main def demoClustering(): Unit = {
  println("--- 数据生成 ---")
  // 生成两个各向同性的高斯分布簇
  val rand = new Random(42)
  val cluster1 = Array.fill(50)(Array(rand.nextGaussian() + 2.0, rand.nextGaussian() + 2.0))
  val cluster2 = Array.fill(50)(Array(rand.nextGaussian() + 10.0, rand.nextGaussian() + 10.0))
  // 添加一些噪声
  val noise = Array.fill(10)(Array(rand.nextDouble() * 15, rand.nextDouble() * 15))

  val X = cluster1 ++ cluster2 ++ noise
  println(s"Total samples: ${X.length}")

  println("\n--- 1. KMeans torch.geometric.demo.Demo ---")
  val kmeans = new KMeans(nClusters = 2)
  kmeans.fit(X)
  println(s"KMeans Centers:\n ${kmeans.cluster_centers_.map(_.mkString(", ")).mkString("\n ")}")
  println(s"Inertia: ${kmeans.inertia_}")

  // 简单预测
  val sample = Array(Array(2.0, 2.0), Array(10.0, 10.0))
  val preds = kmeans.predict(sample)
  println(s"Predictions for (2,2) and (10,10): ${preds.mkString(", ")}")

  println("\n--- 2. DBSCAN torch.geometric.demo.Demo ---")
  // DBSCAN 参数敏感，eps 需要根据数据密度调整
  // 我们的数据两个中心大概在 (2,2) 和 (10,10)，标准差为1。间距较大。
  val dbscan = new DBSCAN(eps = 1.5, minSamples = 5)
  dbscan.fit(X)

  val labels = dbscan.labels_
  val nClusters = labels.distinct.count(_ != -1)
  val nNoise = labels.count(_ == -1)

  println(s"Estimated number of clusters: $nClusters")
  println(s"Estimated number of noise points: $nNoise")
  println(s"Labels (First 10): ${labels.take(10).mkString(", ")}")

  println("\n--- 3. KDTreeV2 Radius Query Check ---")
  val tree = new KDTreeV2(X)
  // 查 (2,2) 附近的点
  val indices = tree.queryRadius(Array(2.0, 2.0), 1.0)
  println(s"Points within radius 1.0 of (2,2): ${indices.length}")
}