import heapq
from collections import defaultdict
from pathlib import Path

import numpy as np
import pcraster as pcr
import xarray as xr
from matplotlib import colormaps
from matplotlib.figure import Figure
from numba import njit
from scipy.ndimage import binary_dilation, find_objects, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, depth_first_order

output_dir = Path(__file__).resolve().parents[3] / "preprocess_output/domains"
output_dir.mkdir(parents=True, exist_ok=True)

# processed LDD, lakes and water bodies, maximum load of a domain
settings = {
    "30min": (
        "/scratch/depfg/7006713/RAWS/catalogue/preprocess_output/ldd/lddsound_30arcminutes_RAWS_2027.nc",
        "/scratch/depfg/sutan101/data/pcrglobwb_input_arise/develop/global_30min_from_gmd_paper_input/routing/surface_water_bodies/waterBodies30min.nc",
        50_000,
    ),
    "05min": (
        "/scratch/depfg/7006713/RAWS/catalogue/preprocess_output/ldd/lddsound_5arcminutes_RAWS_2027.nc",
        "/scratch/depfg/sutan101/data/pcrglobwb_input_arise/develop/global_05min/routing/surface_water_bodies/version_20210330/lakes_and_reservoirs_05min_global_version_20210330.nc",
        300_000,
    ),
    "30sec": (
        "/scratch/depfg/7006713/RAWS/catalogue/preprocess_output/ldd/lddsound_30arcseconds_RAWS_2027.nc",
        "/scratch/depfg/sutan101/data/pcrglobwb_input_arise/develop/global_30sec/routing/surface_water_bodies/version_2020-05-XX/lakes_and_reservoirs_30sec_global_2019_version_202005XX.nc",
        2_300_000,
    ),
}

ldd_mv = 255
basin_mv = -1

mask_weight = 2
earth_radius_km = 6371.0088

drow = np.array([0, 1, 1, 1, 0, 0, 0, -1, -1, -1], dtype=np.int32)
dcol = np.array([0, -1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int32)


@njit
def domain_load(box, cells):
    return (box[..., 0] + box[..., 1]) * (box[..., 2] + box[..., 3]) + mask_weight * cells


class Helpers:
    @staticmethod
    def downstream(ldd, cells):
        code = ldd.ravel()[cells]
        return np.searchsorted(cells, cells + drow[code] * np.int32(ldd.shape[1]) + dcol[code]).astype(np.int32)

    @staticmethod
    @njit
    def flow_order(down):
        inflows = np.zeros(len(down), dtype=np.uint8)
        for v, d in enumerate(down):
            inflows[d] += d != v
        order = np.empty(len(down), dtype=np.int32)
        tail = 0
        for v in range(len(down)):
            if inflows[v] == 0:
                order[tail] = v
                tail += 1
        for i in range(len(down)):
            d = down[order[i]]
            if d != order[i]:
                inflows[d] -= 1
                if inflows[d] == 0:
                    order[tail] = d
                    tail += 1
        return order

    @staticmethod
    @njit
    def first_downstream(order, down, stop):
        found = np.empty(len(down), dtype=np.int32)
        for v in order[::-1]:
            found[v] = v if stop[v] else found[down[v]]
        return found

    @staticmethod
    def contacts(ids):
        padded = np.pad(np.maximum(ids, 0), 1)
        n = int(ids.max()) + 1
        keys = []
        for x, y in ((padded[1:], padded[:-1]), (padded[:, 1:], padded[:, :-1])):
            edge = x != y
            a, b = x[edge].astype(np.int64), y[edge].astype(np.int64)
            keys += [a * n + b, b * n + a]
        keys, counts = np.unique(np.concatenate(keys), return_counts=True)
        return *np.divmod(keys, n), counts

    @staticmethod
    def components(a, b, n):
        graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
        return connected_components(graph, directed=False)[1]

    @staticmethod
    def find_roots(parent):
        while (parent[parent] != parent).any():
            parent = parent[parent]
        return parent

    @staticmethod
    def join(i, j, box, cells, touching, parent):
        box[j] = np.minimum(box[j], box[i])
        cells[j] += cells[i]
        parent[i] = j
        for k in touching.pop(i, ()):
            touching[k].discard(i)
            if k != j:
                touching[k].add(j)
                touching[j].add(k)

    @staticmethod
    @njit
    def sum_rows(ids, row_values):
        total = np.zeros(ids.max() + 1)
        for i in range(ids.shape[0]):
            for v in ids[i]:
                if v > 0:
                    total[v] += row_values[i]
        return total

    @staticmethod
    def areas_km2(ids, lat):
        cellsize = np.deg2rad(abs(float(lat[1] - lat[0])))
        return Helpers.sum_rows(ids, (earth_radius_km * cellsize) ** 2 * np.cos(np.deg2rad(lat)))

    @staticmethod
    def measure(ids, per_degree):
        edges = np.array([(r.start, -r.stop, c.start, -c.stop) for r, c in find_objects(ids)], dtype=np.int64)
        return edges // per_degree * per_degree, np.bincount(ids[ids > 0])[1:]

    @staticmethod
    def relabel(basins, parent):
        lut = np.unique(Helpers.find_roots(parent), return_inverse=True)[1].astype(np.int32)
        lut[0] = basin_mv
        return lut[np.maximum(basins, 0)]

    @staticmethod
    @njit
    def lake_reaches(lake, lake_cells, order, down):
        rank = np.empty(len(down), dtype=np.int32)
        rank[order] = np.arange(len(down), dtype=np.int32)
        held = np.zeros(len(down), dtype=np.bool_)
        seen = np.zeros(len(down), dtype=np.int32)
        k = low = 0
        for v in lake_cells:
            if lake[v] != k:
                k = lake[v]
                low = v
                seen[low] = k
            while seen[v] != k:
                if rank[v] < rank[low]:
                    seen[v] = k
                    held[v] = True
                    v = down[v]
                else:
                    held[low] = True
                    low = down[low]
                    seen[low] = k
        return held

    @staticmethod
    @njit
    def cut_inflows(order, down, node, box, limit):
        n = len(down)
        cells = np.ones(n, dtype=np.int64)
        first = np.full(n, -1, dtype=np.int32)
        following = np.full(n, -1, dtype=np.int32)
        cut = down == np.arange(n)
        total_box = np.empty(4, dtype=np.int64)
        for v in order:
            u = node[v]
            if u != v:
                cells[u] += 1
                box[u] = np.minimum(box[u], box[v])
                continue
            while True:
                total, heaviest, most = cells[v], -1, 0
                total_box[:] = box[v]
                w = first[v]
                while w >= 0:
                    if not cut[w]:
                        total += cells[w]
                        for k in range(4):
                            total_box[k] = min(total_box[k], box[w, k])
                        load = domain_load(box[w], cells[w])
                        if load > most:
                            heaviest, most = w, load
                    w = following[w]
                if domain_load(total_box, total) <= limit or heaviest < 0:
                    break
                cut[heaviest] = True
            cells[v] = total
            box[v] = total_box
            if down[v] != v:
                d = node[down[v]]
                following[v] = first[d]
                first[d] = v
        return cut

    @staticmethod
    def merge_domains(box, cells, is_piece, a, b, max_load):
        load = domain_load(box, cells)
        parent = np.arange(len(cells))
        alive = np.ones(len(cells), dtype=bool)
        touching = defaultdict(set)
        for i, j in zip(a.tolist(), b.tolist()):
            touching[i].add(j)
        island = np.array([i not in touching for i in range(len(cells))])
        never = np.iinfo(np.int64).max

        def cheapest(i):
            others = np.flatnonzero(alive if island[i] else alive & island)
            others = np.append(np.array(sorted(touching[i]), dtype=np.int64), others[others != i])
            if not len(others):
                return never, i, i
            merged = domain_load(np.minimum(box[others], box[i]), cells[others] + cells[i])
            change = merged - load[others] - load[i]
            change[(merged > max_load) | (is_piece[others] & is_piece[i])] = never
            best = change.argmin()
            return change[best], i, int(others[best])

        def merge(i, j):
            Helpers.join(i, j, box, cells, touching, parent)
            is_piece[j] |= is_piece[i]
            load[j] = domain_load(box[j], cells[j])
            alive[i] = False
            island[j] = not touching[j]

        heap = [(w, i) for i, w in enumerate(load.tolist())]
        heapq.heapify(heap)
        while heap:
            w, i = heapq.heappop(heap)
            if alive[i] and w == load[i]:
                change, i, j = cheapest(i)
                if change <= 0:
                    merge(i, j)
                    heapq.heappush(heap, (int(load[j]), j))

        while True:
            change, i, j = min(map(cheapest, np.flatnonzero(alive).tolist()), key=lambda option: option[0])
            if change == never:
                return np.unique(Helpers.find_roots(parent), return_inverse=True)[1], load[alive]
            merge(i, j)


def read_data(ldd_path, lake_path):
    with xr.open_dataset(ldd_path, mask_and_scale=False) as ds:
        lat, lon, ldd = ds["lat"].values, ds["lon"].values, ds["Band1"].values.astype(np.uint8)
    cellsize = float(lon[1] - lon[0])
    pcr.setclone(*ldd.shape, cellsize, float(lon[0]) - cellsize / 2, float(lat[0]) + cellsize / 2)
    ldd = pcr.pcr2numpy(pcr.lddrepair(pcr.numpy2pcr(pcr.Ldd, ldd, ldd_mv)), ldd_mv).astype(np.uint8)
    with xr.open_dataset(lake_path, mask_and_scale=False) as ds:
        lakes_and_water_bodies = ds["waterBodyIds"][-1].values
    return ldd, np.where(lakes_and_water_bodies < 1e19, lakes_and_water_bodies, 0).astype(np.int32), lat, lon


def create_basins(ldd):
    cells = np.flatnonzero(ldd != ldd_mv).astype(np.int32)
    down = Helpers.downstream(ldd, cells)
    is_pit = ldd.ravel()[cells] == 5
    order = Helpers.flow_order(down)
    pit = Helpers.first_downstream(order, down, is_pit)
    pit_id = np.cumsum(is_pit, dtype=np.int32)

    basins = np.full(ldd.shape, basin_mv, dtype=np.int32)
    basins.ravel()[cells] = pit_id[pit]
    return basins


def fold_small_sinks(ldd, basins, lat, sink_max_area_km2=1000.0):
    ring = np.ones((3, 3), dtype=bool)
    pits = ldd == 5
    cluster, n_clusters = label(pits, ring)
    inland = np.ones(n_clusters + 1, dtype=bool)
    inland[cluster[binary_dilation(ldd == ldd_mv, ring)]] = False
    area = Helpers.areas_km2(basins, lat)
    small = np.zeros(len(area), dtype=bool)
    small[basins[pits]] = inland[cluster[pits]]
    small &= area < sink_max_area_km2

    a, b, edges = Helpers.contacts(basins)
    keep = small[a] & (b > 0)
    border = defaultdict(dict)
    for i, j, n in zip(a[keep].tolist(), b[keep].tolist(), edges[keep].tolist()):
        border[i][j] = n
    parent = np.arange(len(area))

    heap = [(area[i], i) for i in np.flatnonzero(small).tolist()]
    heapq.heapify(heap)
    while heap:
        size, i = heapq.heappop(heap)
        if parent[i] != i or size != area[i]:
            continue
        shared = defaultdict(int)
        for j, n in border.pop(i, {}).items():
            while parent[j] != j:
                parent[j] = j = parent[parent[j]]
            if j != i:
                shared[int(j)] += n
        if not shared:
            continue
        j = max(shared, key=shared.get)
        parent[i] = j
        area[j] += area[i]
        if j in border:
            for k, n in shared.items():
                border[j][k] = border[j].get(k, 0) + n
            if area[j] < sink_max_area_km2:
                heapq.heappush(heap, (area[j], j))
    return Helpers.relabel(basins, parent)


def fold_enclosed(basins):
    a, b, _ = Helpers.contacts(basins)
    n = int(basins.max()) + 1
    order, above = depth_first_order(coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n)).tocsr(), 0)
    pre = np.empty(n, dtype=np.int64)
    pre[order] = np.arange(n)
    low = pre.copy()
    np.minimum.at(low, a, pre[b])
    order, above, pre, low = order.tolist(), above.tolist(), pre.tolist(), low.tolist()
    for v in order[:0:-1]:
        low[above[v]] = min(low[above[v]], low[v])
    parent = list(range(n))
    for v in order[1:]:
        u = above[v]
        if parent[u] != u or (u != 0 and low[v] >= pre[u]):
            parent[v] = parent[u]
    return Helpers.relabel(basins, np.array(parent))


def combine_lake_basins(basins, lakes_and_water_bodies):
    shared = (basins > 0) & (lakes_and_water_bodies > 0)
    n = int(basins.max()) + 1
    lake = lakes_and_water_bodies[shared]
    component = Helpers.components(basins[shared], n + lake, n + int(lake.max(initial=0)) + 1)[:n]
    first = np.unique(component, return_index=True)[1]
    return Helpers.relabel(basins, first[component])


def split_basins(ldd, basins, lakes_and_water_bodies, per_degree, max_load):
    heavy = domain_load(*Helpers.measure(basins, per_degree)) > max_load
    if not heavy.any():
        return basins, heavy, np.zeros(0, dtype=np.int64)
    cells = np.flatnonzero(np.append(False, heavy)[np.maximum(basins, 0)]).astype(np.int32)
    row, col = np.divmod(cells, basins.shape[1])
    own = basins.ravel()[cells] - 1
    lake = lakes_and_water_bodies.ravel()[cells]
    lake_cells = np.flatnonzero(lake)
    lake_cells = lake_cells[np.argsort(lake[lake_cells], kind="stable")]
    down = Helpers.downstream(ldd, cells)
    is_pit = down == np.arange(len(down))

    tree = Helpers.first_downstream(Helpers.flow_order(down), down, is_pit)
    size = np.bincount(tree, minlength=len(down))
    pits = np.flatnonzero(is_pit)
    pits = pits[np.lexsort((-size[pits], own[pits]))]
    joined = np.zeros(len(down), dtype=bool)
    joined[pits[np.unique(own[pits], return_index=True)[1]]] = True
    inner = np.flatnonzero(~joined[tree])
    a, b = lake_cells[:-1], lake_cells[1:]
    across = (lake[a] == lake[b]) & (tree[a] != tree[b])
    a, b = a[across], b[across]
    src, dst = [tree[a], tree[b]], [b, a]
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        near = np.ravel_multi_index((row[inner] + dr, col[inner] + dc), basins.shape, mode="clip")
        ok = basins.ravel()[near] == own[inner] + 1
        src.append(tree[inner[ok]])
        dst.append(np.searchsorted(cells, near[ok].astype(np.int32)))
    src, dst = np.concatenate(src), np.concatenate(dst)
    while (ready := np.flatnonzero(~joined[src] & joined[tree[dst]])).size:
        sinks, first = np.unique(src[ready], return_index=True)
        down[sinks] = dst[ready[first]]
        joined[sinks] = True
    order = Helpers.flow_order(down)

    node = Helpers.first_downstream(order, down, ~Helpers.lake_reaches(lake, lake_cells, order, down))
    box = np.stack([row, -row - 1, col, -col - 1], axis=1) // per_degree * per_degree
    ends = Helpers.cut_inflows(order, down, node, box, max_load)
    outlets = np.flatnonzero(ends & (down != np.arange(len(down))))

    basin = np.append(np.arange(len(heavy)), own[outlets])
    piece = own.copy()
    piece[outlets] = np.arange(len(heavy), len(basin))
    piece = piece[Helpers.first_downstream(order, down, ends)]
    following = np.full(len(basin), -1)
    following[piece[outlets]] = piece[down[outlets]]
    pieces = basins.copy()
    pieces.ravel()[cells] = piece + 1
    root = merge_pieces(basin, *Helpers.measure(pieces, per_degree), following, Helpers.contacts(pieces))

    lowest = np.arange(len(basin))
    np.minimum.at(lowest, root, np.arange(len(basin)))
    kept, new_id = np.unique(lowest[root], return_inverse=True)
    pieces.ravel()[cells] = new_id[piece] + 1
    outlets = outlets[(root[piece[outlets]] != root[piece[down[outlets]]]) & ~is_pit[outlets]]
    return pieces, np.append(heavy, np.ones(len(kept) - len(heavy), dtype=bool)), cells[outlets].astype(np.int64)


def merge_pieces(basin, box, cells, following, pairs):
    limit = np.zeros(len(basin), dtype=np.int64)
    np.maximum.at(limit, basin, domain_load(box, cells))
    parent = np.arange(len(basin))
    inflows, touching = defaultdict(set), defaultdict(set)
    linked = np.flatnonzero(following >= 0)
    for i in linked.tolist():
        inflows[int(following[i])].add(i)
    a, b = (p[(pairs[0] > 0) & (pairs[1] > 0)] - 1 for p in pairs[:2])
    for i, j in zip(*(p[basin[a] == basin[b]].tolist() for p in (a, b))):
        touching[i].add(j)
    heap = []

    def merged_load(i, j):
        return int(domain_load(np.minimum(box[i], box[j]), cells[i] + cells[j]))

    def offer(i):
        partners = set(inflows[i])
        if following[i] >= 0:
            partners |= {int(following[i])} | {j for j in touching[i] if following[j] == following[i]}
        for j in partners:
            if (total := merged_load(i, j)) <= limit[basin[i]]:
                heapq.heappush(heap, (total, i, j))

    for i in np.union1d(linked, following[linked]).tolist():
        offer(i)
    while heap:
        total, i, j = heapq.heappop(heap)
        if following[j] == i:
            i, j = j, i
        if parent[i] != i or parent[j] != j or total != merged_load(i, j) or not (
                following[i] == j or (following[i] == following[j] >= 0 and j in touching[i])):
            continue
        inflows[int(following[i])].discard(i)
        for k in inflows.pop(i, ()):
            following[k] = j
            inflows[j].add(k)
        Helpers.join(i, j, box, cells, touching, parent)
        for k in [j, *inflows[j], *touching[j]]:
            offer(k)
    return Helpers.find_roots(parent)


def create_domains(basins, is_piece, per_degree, max_load):
    box, cells = Helpers.measure(basins, per_degree)
    a, b, _ = Helpers.contacts(basins)
    a, b = (p[(a > 0) & (b > 0)] - 1 for p in (a, b))

    same = (box[a] == box[b]).all(axis=1) & ~is_piece[a] & ~is_piece[b]
    patch = Helpers.components(a[same], b[same], len(cells))
    landmass = Helpers.components(a, b, len(cells))
    patches = np.bincount(landmass[np.unique(patch, return_index=True)[1]])
    patch[patches[landmass] == 1] = -1
    _, first, group = np.unique(np.column_stack([abs(box), patch]), axis=0, return_index=True, return_inverse=True)
    cells = np.bincount(group, weights=cells).astype(np.int64)
    piece_group = np.zeros(len(cells), dtype=bool)
    piece_group[group[is_piece]] = True
    a, b = group[a], group[b]
    merged, load = Helpers.merge_domains(box[first], cells, piece_group, a[a != b], b[a != b], max_load)

    order = np.argsort(-load, kind="stable")
    rank = np.empty(len(load), dtype=np.int32)
    rank[order] = np.arange(1, len(load) + 1)
    return np.append(np.int32(basin_mv), rank[merged[group]])[np.maximum(basins, 0)]


def write_domains(resolution, ldd, domains, outlets, lat, lon, source):
    row, col = np.divmod(outlets, ldd.shape[1])
    to_row, to_col = row + drow[ldd[row, col]], col + dcol[ldd[row, col]]
    link_from, link_to = domains[row, col], domains[to_row, to_col]
    n = int(domains.max())
    group = Helpers.components(link_from - 1, link_to - 1, n).astype(np.int32) + 1
    first_row, n_rows, first_col, n_cols = np.array(
        [(r.start, r.stop - r.start, c.start, c.stop - c.start) for r, c in find_objects(domains)], dtype=np.int32).T
    grid, domain, link = ("lat", "lon"), "domain_id", "link"
    ds = xr.Dataset(
        {name: (dims, values, {"long_name": long_name}) for name, dims, values, long_name in [
            ("domain", grid, domains, "model domain id (set of whole basins and at most one piece of a split basin)"),
            ("group", domain, group, "group of domains linked by discharge, to be run together"),
            ("first_row", domain, first_row, "northernmost row of the clone, counted from 0"),
            ("first_col", domain, first_col, "westernmost column of the clone, counted from 0"),
            ("n_rows", domain, n_rows, "number of rows of the clone"),
            ("n_cols", domain, n_cols, "number of columns of the clone"),
            ("link_from", link, link_from, "domain that discharges"),
            ("link_to", link, link_to, "domain that receives the discharge"),
            ("outlet_lat", link, lat[row], "latitude of the last cell in link_from"),
            ("outlet_lon", link, lon[col], "longitude of the last cell in link_from"),
            ("inlet_lat", link, lat[to_row], "latitude of the first cell in link_to"),
            ("inlet_lon", link, lon[to_col], "longitude of the first cell in link_to")]},
        coords={"domain_id": np.arange(1, n + 1, dtype=np.int32),
                "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
                "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"})},
        attrs={"source": source})
    encoding = {name: {"dtype": "f8", "_FillValue": None} for name in grid}
    encoding["domain"] = {"dtype": "i4", "zlib": True, "complevel": 4, "_FillValue": basin_mv,
                          "chunksizes": tuple(min(1024, size) for size in ldd.shape)}
    ds.to_netcdf(output_dir / f"domains_{resolution}.nc", engine="netcdf4", encoding=encoding)
    return ds


def plot_domains(ax, resolution, ds):
    step, repeat = max(1, ds.sizes["lon"] // 4320), max(1, 4320 // ds.sizes["lon"])
    domains = np.maximum(ds["domain"].values[::step, ::step], 0).repeat(repeat, axis=0).repeat(repeat, axis=1)
    group = np.append(0, ds["group"].values)[domains]
    palette = np.vstack([[1, 1, 1], colormaps["tab20"].colors]).astype(np.float32)
    image = palette[np.where(group > 0, 1 + group % 20, 0)]
    for axis in (0, 1):
        image[np.roll(domains, 1, axis) != domains] = 0
    ax.imshow(image, extent=(-180, 180, -90, 90), interpolation="nearest")
    ax.set(title=resolution, ylim=(-60, 90))


if __name__ == "__main__":
    fig = Figure(figsize=(20, 27), layout="constrained")
    axes = fig.subplots(len(settings))
    for ax, (resolution, (ldd_path, lake_path, max_load)) in zip(axes, settings.items()):
        ldd, lakes_and_water_bodies, lat, lon = read_data(ldd_path, lake_path)
        per_degree = round(1 / abs(float(lat[1] - lat[0])))
        basins = create_basins(ldd)
        basins = fold_small_sinks(ldd, basins, lat)
        basins = fold_enclosed(basins)
        basins = combine_lake_basins(basins, lakes_and_water_bodies)

        pieces, is_piece, outlets = split_basins(ldd, basins, lakes_and_water_bodies, per_degree, max_load)
        domains = create_domains(pieces, is_piece, per_degree, max_load)

        ds = write_domains(resolution, ldd, domains, outlets, lat, lon, ldd_path)
        plot_domains(ax, resolution, ds)
    fig.savefig(output_dir / "domains_summary.png", dpi=300)
