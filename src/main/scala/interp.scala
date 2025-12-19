import java.io.*
import scala.math.*
import scala.util.Sorting

// ==========================================
// 1. 基础工具 (二分查找与矩阵求解)
// ==========================================
object InterpUtils {

  /**
   * 二分查找 (searchsorted)
   * 查找 value 应该插入 sortedArr 的位置，使得数组保持有序。
   * 返回 index i，满足 sortedArr(i-1) <= value < sortedArr(i)
   * 实际上我们要找的是区间左端点 index，使得 arr(index) <= value < arr(index+1)
   */
  def searchSorted(arr: Array[Double], value: Double): Int = {
    var low = 0
    var high = arr.length - 1

    // 处理边界
    if (value <= arr.head) return 0
    if (value >= arr.last) return arr.length - 2 // 返回倒数第二个索引作为区间起点

    while (low <= high) {
      val mid = (low + high) >>> 1
      val midVal = arr(mid)

      if (midVal < value) low = mid + 1
      else if (midVal > value) high = mid - 1
      else return mid // 刚好相等
    }
    // value 未找到，low 是插入点。我们返回 low-1 作为区间左端点
    // 但需确保不越界
    math.min(math.max(0, low - 1), arr.length - 2)
  }

  /**
   * Thomas Algorithm 求解三对角矩阵 (Tridiagonal Matrix Algorithm)
   * 用于 Cubic Spline 的求解
   * Ax = d
   * @param a 下对角线 (lower)
   * @param b 主对角线 (diagonal)
   * @param c 上对角线 (upper)
   * @param d 右侧向量 (RHS)
   * @return 解向量 x
   */
  def solveTridiagonal(a: Array[Double], b: Array[Double], c: Array[Double], d: Array[Double]): Array[Double] = {
    val n = d.length
    val cPrime = new Array[Double](n)
    val dPrime = new Array[Double](n)
    val x = new Array[Double](n)

    // 1. 前向消元 (Forward elimination)
    cPrime(0) = c(0) / b(0)
    dPrime(0) = d(0) / b(0)

    for (i <- 1 until n) {
      val temp = b(i) - a(i - 1) * cPrime(i - 1)
      if (i < n - 1) {
        cPrime(i) = c(i) / temp
      }
      dPrime(i) = (d(i) - a(i - 1) * dPrime(i - 1)) / temp
    }

    // 2. 回代 (Back substitution)
    x(n - 1) = dPrime(n - 1)
    for (i <- n - 2 to 0 by -1) {
      x(i) = dPrime(i) - cPrime(i) * x(i + 1)
    }

    x
  }
}

// ==========================================
// 2. 一维线性插值 (Interp1d)
// ==========================================

/**
 * Interp1d: 线性插值
 * 支持 extrapolation (fill="extrapolate")
 */
class Interp1d(x: Array[Double], y: Array[Double]) extends Serializable {
  require(x.length == y.length, "x and y must have same length")
  require(x.length >= 2, "At least 2 points required")

  // 确保 x 是有序的，如果不是，需要对 x, y 同时排序
  // 这里简化处理：假设 x 已经有序，或者在外部处理好。
  // 为了健壮性，我们可以强制检查：
  private val (sortedX, sortedY) = {
    val pairs = x.zip(y).sortBy(_._1)
    (pairs.map(_._1), pairs.map(_._2))
  }

  /**
   * 对单个值进行插值
   */
  def apply(v: Double): Double = {
    val n = sortedX.length

    // 1. 查找区间
    val idx = InterpUtils.searchSorted(sortedX, v)

    // 2. 获取两点
    val x0 = sortedX(idx)
    val x1 = sortedX(idx + 1)
    val y0 = sortedY(idx)
    val y1 = sortedY(idx + 1)

    // 3. 线性公式: y = y0 + (x - x0) * slope
    val slope = (y1 - y0) / (x1 - x0)
    y0 + (v - x0) * slope
  }

  /**
   * 对数组进行插值
   */
  def apply(vs: Array[Double]): Array[Double] = vs.map(apply)
}

// ==========================================
// 3. 三次样条插值 (CubicSpline)
// ==========================================

/**
 * CubicSpline: 分段三次多项式插值
 * 保证一阶和二阶导数连续。
 * 实现：自然样条 (Natural Spline)，即端点二阶导数为 0。
 */
class CubicSpline(x: Array[Double], y: Array[Double]) extends Serializable {
  require(x.length == y.length)
  require(x.length >= 3, "CubicSpline requires at least 3 points")

  // 1. 排序数据
  private val (sx, sy) = {
    val pairs = x.zip(y).sortBy(_._1)
    (pairs.map(_._1), pairs.map(_._2))
  }

  // 2. 预计算系数
  // S_i(x) = a_i + b_i(x-x_i) + c_i(x-x_i)^2 + d_i(x-x_i)^3
  private val n = sx.length - 1 // 区间数量
  private val a = sy.dropRight(1) // a_i 就是 y_i
  private val b = new Array[Double](n)
  private val c = new Array[Double](n + 1) // 需要计算 n+1 个矩 (二阶导数相关)
  private val d = new Array[Double](n)

  init()

  private def init(): Unit = {
    val h = new Array[Double](n)
    for (i <- 0 until n) h(i) = sx(i + 1) - sx(i)

    // 构建三对角矩阵方程求解 c (curvature / 2)
    // 根据 Natural Spline 推导：
    // M_i = 2 * c_i
    // h_i * c_i + 2(h_i + h_{i+1}) * c_{i+1} + h_{i+1} * c_{i+2} = 3 * (...)

    // 这里我们直接构建标准方程 Ax = rhs
    // 大小为 n-1 (排除首尾两个自然边界 0)

    val size = n - 1
    if (size > 0) {
      val matA = new Array[Double](size - 1) // 下对角
      val matB = new Array[Double](size)     // 主对角
      val matC = new Array[Double](size - 1) // 上对角
      val rhs = new Array[Double](size)

      for (i <- 0 until size) {
        // 对应内部节点 i+1
        matB(i) = 2.0 * (h(i) + h(i+1))
        if (i > 0) matA(i - 1) = h(i)
        if (i < size - 1) matC(i) = h(i+1)

        rhs(i) = 3.0 * ((sy(i+2) - sy(i+1)) / h(i+1) - (sy(i+1) - sy(i)) / h(i))
      }

      // 求解中间的 c
      val cSolved = InterpUtils.solveTridiagonal(matA, matB, matC, rhs)

      // 填充回 c 数组 (c_0 = 0, c_n = 0 自然边界)
      for (i <- 0 until size) c(i + 1) = cSolved(i)
    }

    // 计算 b 和 d
    for (i <- 0 until n) {
      d(i) = (c(i + 1) - c(i)) / (3.0 * h(i))
      b(i) = (sy(i + 1) - sy(i)) / h(i) - h(i) * (c(i + 1) + 2.0 * c(i)) / 3.0
    }
  }

  def apply(v: Double): Double = {
    // 找到区间 i
    val i = InterpUtils.searchSorted(sx, v)
    val dx = v - sx(i)
    // Horner's method: a + dx * (b + dx * (c + dx * d))
    a(i) + dx * (b(i) + dx * (c(i) + dx * d(i)))
  }

  def apply(vs: Array[Double]): Array[Double] = vs.map(apply)
}

// ==========================================
// 4. 二维双线性插值 (Interp2d)
// ==========================================

/**
 * Interp2d: 基于规则网格的双线性插值 (Bilinear Interpolation)
 * 类似于 scipy.interpolate.RegularGridInterpolator (2D case)
 * * @param xGrid x轴坐标 (长度 Nx)
 * @param yGrid y轴坐标 (长度 Ny)
 * @param zValues z值矩阵 (Nx 行, Ny 列) - 注意：z(i)(j) 对应 (x(i), y(j))
 */
class Interp2d(xGrid: Array[Double], yGrid: Array[Double], zValues: Array[Array[Double]]) extends Serializable {
  require(xGrid.length == zValues.length, "zValues rows must match xGrid length")
  require(yGrid.length == zValues(0).length, "zValues cols must match yGrid length")

  // 确保网格有序
  // 这里简化：假设输入已经是有序网格

  def apply(x: Double, y: Double): Double = {
    // 1. 找到 x 和 y 的网格区间
    val i = InterpUtils.searchSorted(xGrid, x)
    val j = InterpUtils.searchSorted(yGrid, y)

    // 2. 获取四个角点
    val x1 = xGrid(i); val x2 = xGrid(i + 1)
    val y1 = yGrid(j); val y2 = yGrid(j + 1)

    val z11 = zValues(i)(j)     // Bottom-Left
    val z12 = zValues(i)(j + 1) // Top-Left
    val z21 = zValues(i + 1)(j) // Bottom-Right
    val z22 = zValues(i + 1)(j + 1) // Top-Right

    // 3. 双线性插值公式
    // 先在 x 方向插值两次
    val r1 = ((x2 - x) * z11 + (x - x1) * z21) / (x2 - x1)
    val r2 = ((x2 - x) * z12 + (x - x1) * z22) / (x2 - x1)

    // 再在 y 方向插值一次
    val p = ((y2 - y) * r1 + (y - y1) * r2) / (y2 - y1)

    p
  }

  def apply(xs: Array[Double], ys: Array[Double]): Array[Double] = {
    require(xs.length == ys.length)
    xs.zip(ys).map { case (xi, yi) => apply(xi, yi) }
  }
}

// ==========================================
// 测试主程序
// ==========================================
@main def demoInterpolation(): Unit = {
  println("--- 1. Interp1d (Linear) ---")
  val x = Array(0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
  val y = x.map(v => v * v) // y = x^2

  val linear = new Interp1d(x, y)
  // 在 2.5 处插值，真实值 6.25。线性插值应该是 (4+9)/2 = 6.5
  println(f"Interp1d(2.5): ${linear(2.5)}%.4f (Expected ~6.5)")

  println("\n--- 2. CubicSpline ---")
  // 使用 Sin 函数测试，三次样条应该非常接近真实值
  val x_sin = (0 to 10).map(_ * Math.PI / 2.0).toArray // 0, PI/2, PI ...
  val y_sin = x_sin.map(Math.sin)

  val spline = new CubicSpline(x_sin, y_sin)
  val testX = Math.PI / 4.0 // 45度
  val predY = spline(testX)
  val trueY = Math.sin(testX) // 0.7071

  println(f"CubicSpline(PI/4): $predY%.6f (True: $trueY%.6f)")
  println("  -> Error is very small compared to linear interpolation.")

  println("\n--- 3. Interp2d (Bilinear) ---")
  // z = x + y
  val xg = Array(0.0, 1.0, 2.0)
  val yg = Array(0.0, 1.0, 2.0)
  val zg = Array.ofDim[Double](3, 3)
  for(i <- 0 until 3; j <- 0 until 3) {
    zg(i)(j) = xg(i) + yg(j)
  }

  val interp2d = new Interp2d(xg, yg, zg)
  // Test point (0.5, 0.5), result should be 1.0
  val res2d = interp2d(0.5, 0.5)
  println(f"Interp2d(0.5, 0.5): $res2d%.4f (Expected 1.0)")

  // Test point (1.5, 0.5), result should be 2.0
  println(f"Interp2d(1.5, 0.5): ${interp2d(1.5, 0.5)}%.4f (Expected 2.0)")
}