using System.Collections.Concurrent;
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
    public int RequiredCount { get; }
    readonly Vector4[] data;
    readonly record struct Replacement(int Index, Vector4 Value);
    readonly Replacement[] compact;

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
        var pending = new ConcurrentDictionary<(int Level, int X, int Y, int Z), byte>();
        Vector4[]? output = null;
        for (int round = 0; round < Depth && total + extra + 8 <= Budget; round++)
        {
            pending.Clear();
            Walk();
            if (pending.IsEmpty) break;
            int capacity = (Budget - total - extra) / 8;
            var cells = pending.Keys;
            Parallel.ForEach(cells.Count <= capacity ? cells : cells.Order().Take(capacity), Split);
            extra += 8 * Math.Min(cells.Count, capacity);
        }
        RequiredCount = total;
        int next = roots.Length, tail = total;
        for (int i = 0; i < roots.Length; i++) Assign(ref roots[i]);
        data = output = new Vector4[tail];
        var changes = new List<Replacement>();
        Walk(tail > total ? changes : null);
        compact = changes.ToArray();

        void Walk(List<Replacement>? changes = null) => Parallel.For(0, roots.Length,
            () => changes == null ? null : new List<Replacement>(),
            (i, _, local) =>
            {
                if (roots[i] == null && output == null) return local;
                Span<float> corners = stackalloc float[8];
                ReadCorners(i, corners);
                Emit(i, roots[i], i % X, i / X % Y, i / (X * Y), 0, corners, corners, local);
                return local;
            },
            local =>
            {
                if (changes != null && local != null)
                    lock (changes) changes.AddRange(local);
            });

        void Split((int Level, int X, int Y, int Z) cell)
        {
            var (level, x, y, z) = cell;
            float h = Step / (2 << level);
            var p = origin + new Vector3(x, y, z) * (2 * h);
            var branch = new Branch { First = -1 };
            Span<float> grid = branch.Grid;
            for (int k = 1; k < 26; k++)
            {
                int i = k % 3, j = k / 3 % 3, l = k / 9;
                if (((i | j | l) & 1) != 0) grid[k] = field.Distance(p + new Vector3(i, j, l) * h);
            }
            ref Branch? slot = ref roots[(x >> level) + X * ((y >> level) + Y * (z >> level))];
            while (level-- > 0)
                slot = ref slot!.Children[((x >> level) & 1) | (((y >> level) & 1) << 1) | (((z >> level) & 1) << 2)];
            slot = branch;
        }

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
            if (node.First < 0)
            {
                node.First = tail;
                tail += 8;
            }
            else
            {
                node.First = next;
                next += 8;
            }
            for (int i = 0; i < 8; i++) Assign(ref node.Children[i]);
        }

        void Match(Span<float> grid, ReadOnlySpan<float> exact, int x, int y, int z, int level, int mid, int u, int v)
        {
            if ((uint)(x >> level) >= X || (uint)(y >> level) >= Y || (uint)(z >> level) >= Z) return;
            var node = roots[(x >> level) + X * ((y >> level) + Y * (z >> level))];
            int shift = level;
            while (node != null && shift > 0)
            {
                shift--;
                node = node.Children[((x >> shift) & 1) | (((y >> shift) & 1) << 1) | (((z >> shift) & 1) << 2)];
            }
            if (node != null) return;
            bool matched = v == 0 ? MatchEdge(grid, exact, mid, u, tolerance) : MatchFace(grid, exact, mid, u, v, tolerance);
            if (!matched && output == null)
                pending.TryAdd((level - shift, x >> shift, y >> shift, z >> shift), 0);
        }

        void Emit(int index, Branch? node, int x, int y, int z, int level, ReadOnlySpan<float> corners, ReadOnlySpan<float> original, List<Replacement>? replacements)
        {
            if (output != null)
            {
                float step = Step / (1 << level);
                output[index] = node == null ? Pack(corners, step) : new Vector4(-1 - node.First, 0, 0, 0);
                if (replacements != null && index < total && (node == null ? !original.SequenceEqual(corners) : node.First >= total))
                {
                    var value = Pack(original, step);
                    if (value != output[index]) replacements.Add(new(index, value));
                }
            }
            if (node == null) return;
            int first = node.First;
            ReadOnlySpan<float> exact = node.Grid;
            Span<float> grid = stackalloc float[27];
            exact.CopyTo(grid);
            for (int i = 0; i < 8; i++)
                grid[2 * Offset(i)] = corners[i];
            const int center = 13;
            for (int u = -1; includeExtra && u <= 1; u += 2)
            {
                Match(grid, exact, x + u, y, z, level, center + u, 3, 9);
                Match(grid, exact, x, y + u, z, level, center + 3 * u, 1, 9);
                Match(grid, exact, x, y, z + u, level, center + 9 * u, 1, 3);
                for (int v = -1; v <= 1; v += 2)
                {
                    Match(grid, exact, x + u, y + v, z, level, center + u + 3 * v, 9, 0);
                    Match(grid, exact, x + u, y, z + v, level, center + u + 9 * v, 3, 0);
                    Match(grid, exact, x, y + u, z + v, level, center + 3 * u + 9 * v, 1, 0);
                }
            }
            Span<float> child = stackalloc float[8];
            Span<float> raw = stackalloc float[8];
            for (int i = 0; i < 8; i++)
            {
                ReadChild(grid, i, child);
                if (replacements != null && first < total) ReadChild(exact, i, raw);
                Emit(first + i, node.Children[i], 2 * x + (i & 1), 2 * y + ((i >> 1) & 1), 2 * z + (i >> 2), level + 1, child, raw, replacements);
            }
        }
    }

    static bool Set(Span<float> grid, ReadOnlySpan<float> exact, int mid, float value, float slack)
    {
        float limit = MathF.Abs(exact[mid]);
        if (MathF.Abs(value) - limit > slack + 0.2f * limit) return false;
        grid[mid] = value;
        return true;
    }

    static bool MatchEdge(Span<float> grid, ReadOnlySpan<float> exact, int mid, int stride, float slack) =>
        Set(grid, exact, mid, (grid[mid - stride] + grid[mid + stride]) * 0.5f, slack);

    static bool MatchFace(Span<float> grid, ReadOnlySpan<float> exact, int mid, int u, int v, float slack) =>
        MatchEdge(grid, exact, mid - u, v, slack) & MatchEdge(grid, exact, mid + u, v, slack)
        & MatchEdge(grid, exact, mid - v, u, slack) & MatchEdge(grid, exact, mid + v, u, slack)
        & Set(grid, exact, mid, (grid[mid - u - v] + grid[mid - u + v] + grid[mid + u - v] + grid[mid + u + v]) * 0.25f, slack);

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

    public void WriteRequired(float[] destination, int texel)
    {
        var target = MemoryMarshal.Cast<float, Vector4>(destination.AsSpan(texel * 4, RequiredCount * 4));
        data.AsSpan(0, RequiredCount).CopyTo(target);
        foreach (var change in compact) target[change.Index] = change.Value;
    }

    public void Write(float[] destination, int texel) =>
        MemoryMarshal.Cast<Vector4, float>(data.AsSpan()).CopyTo(destination.AsSpan(texel * 4));
}
