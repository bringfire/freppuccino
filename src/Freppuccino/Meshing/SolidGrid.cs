using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Freppuccino.Meshing;

public sealed class SolidGrid
{
    public const int MaxDepth = 5;
    const int Budget = 2_000_000;
    public int X { get; }
    public int Y { get; }
    public int Z { get; }
    public float Step { get; }
    public int Depth { get; private set; }
    public int Count => data.Length;
    readonly Vector4[] data;

    [InlineArray(8)]
    struct Children { Branch? first; }

    [InlineArray(27)]
    struct Samples { float first; }

    sealed class Branch
    {
        public int First;
        public Samples Grid;
        public Children Children;
    }

    public SolidGrid(SolidField field, Vector3 half, float tolerance)
    {
        Step = MathF.Max(half.X, MathF.Max(half.Y, half.Z)) / 16;
        int Size(float radius) => 8 + 2 * (int)MathF.Ceiling(radius / Step);
        X = Size(half.X);
        Y = Size(half.Y);
        Z = Size(half.Z);
        var origin = new Vector3(X, Y, Z) * (-0.5f * Step);
        int stride = X + 1, layer = stride * (Y + 1);
        float[] samples = new float[layer * (Z + 1)];
        Parallel.For(0, Z + 1, z =>
        {
            for (int y = 0; y <= Y; ++y)
                for (int x = 0; x <= X; ++x)
                    samples[x + y * stride + z * layer] = field.Distance(origin + new Vector3(x, y, z) * Step);
        });
        var roots = new Branch?[X * Y * Z];
        int total, extra;
        for (Depth = MaxDepth; ; Depth--)
        {
            total = roots.Length;
            extra = 0;
            Parallel.For(0, Z * Y, row =>
            {
                int z = row / Y, y = row % Y;
                Span<float> corners = stackalloc float[8];
                for (int x = 0; x < X; ++x)
                {
                    ReadCorners(x + row * X, corners);
                    roots[x + row * X] = Cell(origin + new Vector3(x, y, z) * Step, Step, Depth, corners);
                    if (Volatile.Read(ref total) > Budget) return;
                }
            });
            if (total <= Budget) break;
        }
        bool includeExtra = total + extra <= Budget;
        int next = roots.Length;
        for (int i = 0; i < roots.Length; i++) Assign(ref roots[i]);
        data = new Vector4[next];
        Parallel.For(0, roots.Length, i =>
        {
            Span<float> corners = stackalloc float[8];
            ReadCorners(i, corners);
            Emit(i, roots[i], i % X, i / X % Y, i / (X * Y), 0, corners);
        });

        void ReadCorners(int index, Span<float> corners)
        {
            int i = index % X + index / X % Y * stride + index / (X * Y) * layer;
            for (int j = 0; j < 8; j++)
                corners[j] = samples[i + (j & 1) + ((j >> 1) & 1) * stride + (j >> 2) * layer];
        }

        Branch? Cell(Vector3 p, float step, int depth, ReadOnlySpan<float> d)
        {
            bool refineBlend = step >= Step * 0.5f;
            if (depth == 0 || MathF.Abs(d[0]) > (refineBlend ? 3.5f : 1.8f) * step) return null;
            float h = step * 0.5f;
            float mid = field.Distance(p + new Vector3(h));
            bool offSurface = MathF.Abs(mid) > 1.1f * step || MathF.Abs(d[0]) > 1.8f * step;
            if (offSurface)
            {
                if (!refineBlend || MathF.Abs(mid) > 2.6f * step) return null;
                float sum = 0;
                foreach (float v in d) sum += v;
                if (MathF.Abs(mid - sum / 8) <= MathF.Abs(mid) / 16) return null;
            }
            Span<float> grid = stackalloc float[27];
            for (int j = 0; j < 8; j++)
                grid[2 * Offset(j)] = d[j];
            grid[13] = mid;
            float error = 0;
            for (int k = 1; k < 27; k++)
            {
                int x = k % 3, y = k / 3 % 3, z = k / 9;
                if (((x | y | z) & 1) == 0 || k == 13) continue;
                grid[k] = field.Distance(p + new Vector3(x, y, z) * h);
            }
            for (int k = 1; k < 26; k++)
            {
                if (k % 3 == 1) error = MathF.Max(error, MathF.Abs(grid[k] - 0.5f * (grid[k - 1] + grid[k + 1])));
                if (k / 3 % 3 == 1) error = MathF.Max(error, MathF.Abs(grid[k] - 0.5f * (grid[k - 3] + grid[k + 3])));
                if (k / 9 == 1) error = MathF.Max(error, MathF.Abs(grid[k] - 0.5f * (grid[k - 9] + grid[k + 9])));
            }
            if (error <= tolerance) return null;
            if (offSurface) Interlocked.Add(ref extra, 8);
            else if (Interlocked.Add(ref total, 8) > Budget) return null;
            var branch = new Branch { First = offSurface ? -1 : 0 };
            grid.CopyTo(branch.Grid);
            if (offSurface || depth == 1) return branch;
            Span<float> child = stackalloc float[8];
            for (int i = 0; i < 8; i++)
            {
                ReadChild(grid, i, child);
                var offset = new Vector3(i & 1, (i >> 1) & 1, i >> 2);
                branch.Children[i] = Cell(p + offset * h, h, depth - 1, child);
            }
            return branch;
        }

        void Assign(ref Branch? node)
        {
            if (node == null) return;
            if (node.First < 0 && !includeExtra)
            {
                node = null;
                return;
            }
            node.First = next;
            next += 8;
            for (int i = 0; i < 8; i++) Assign(ref node.Children[i]);
        }

        bool IsCoarser(int x, int y, int z, int level)
        {
            if ((uint)(x >> level) >= X || (uint)(y >> level) >= Y || (uint)(z >> level) >= Z) return false;
            var node = roots[(x >> level) + X * ((y >> level) + Y * (z >> level))];
            while (node != null && level > 0)
            {
                level--;
                node = node.Children[((x >> level) & 1) | (((y >> level) & 1) << 1) | (((z >> level) & 1) << 2)];
            }
            return node == null;
        }

        void Emit(int index, Branch? node, int x, int y, int z, int level, ReadOnlySpan<float> corners)
        {
            if (node == null)
            {
                data[index] = Pack(corners, Step / (1 << level));
                return;
            }
            int first = node.First;
            data[index] = new Vector4(-1 - first, 0, 0, 0);
            Span<float> grid = node.Grid;
            for (int i = 0; i < 8; i++)
                grid[2 * Offset(i)] = corners[i];
            const int center = 13;
            for (int u = -1; u <= 1; u += 2)
            {
                if (IsCoarser(x + u, y, z, level)) MatchFace(grid, center + u, 3, 9);
                if (IsCoarser(x, y + u, z, level)) MatchFace(grid, center + 3 * u, 1, 9);
                if (IsCoarser(x, y, z + u, level)) MatchFace(grid, center + 9 * u, 1, 3);
                for (int v = -1; v <= 1; v += 2)
                {
                    if (IsCoarser(x + u, y + v, z, level)) MatchEdge(grid, center + u + 3 * v, 9);
                    if (IsCoarser(x + u, y, z + v, level)) MatchEdge(grid, center + u + 9 * v, 3);
                    if (IsCoarser(x, y + u, z + v, level)) MatchEdge(grid, center + 3 * u + 9 * v, 1);
                }
            }
            Span<float> child = stackalloc float[8];
            for (int i = 0; i < 8; i++)
            {
                ReadChild(grid, i, child);
                Emit(first + i, node.Children[i], 2 * x + (i & 1), 2 * y + ((i >> 1) & 1), 2 * z + (i >> 2), level + 1, child);
            }
        }
    }

    static void MatchEdge(Span<float> grid, int mid, int stride) =>
        grid[mid] = (grid[mid - stride] + grid[mid + stride]) * 0.5f;

    static void MatchFace(Span<float> grid, int mid, int u, int v)
    {
        MatchEdge(grid, mid - u, v);
        MatchEdge(grid, mid + u, v);
        MatchEdge(grid, mid - v, u);
        MatchEdge(grid, mid + v, u);
        grid[mid] = (grid[mid - u] + grid[mid + u]) * 0.5f;
    }

    static int Offset(int i) => (i & 1) + 3 * ((i >> 1) & 1) + 9 * (i >> 2);

    static void ReadChild(ReadOnlySpan<float> grid, int i, Span<float> child)
    {
        int start = Offset(i);
        for (int j = 0; j < 8; j++)
            child[j] = grid[start + Offset(j)];
    }

    static Vector4 Pack(ReadOnlySpan<float> d, float step)
    {
        float max = 0;
        foreach (float v in d) max = MathF.Max(max, MathF.Abs(v));
        bool far = max > (2047f / 512) * step;
        float scale = (far ? 16 : 512) / step;
        int Q(float x) => Math.Clamp(2048 + (int)MathF.Round(x * scale), 0, 4095);
        int Pair(float a, float b) => Q(a) + 4096 * Q(b);
        int y = Pair(d[1], d[5]);
        return new Vector4(Pair(d[0], d[4]), far ? -1 - y : y, Pair(d[2], d[6]), Pair(d[3], d[7]));
    }

    public void Write(float[] destination, int texel) =>
        MemoryMarshal.Cast<Vector4, float>(data.AsSpan()).CopyTo(destination.AsSpan(texel * 4));
}
