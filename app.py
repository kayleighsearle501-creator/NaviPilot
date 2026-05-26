"""
NaviPilot - Autonomous Vessel GNC System
A multi-layer Guidance-Navigation-Control architecture for marine route planning.

Architecture:
  L1 Geographic   : OSM vector → rasterize
  L2 Navigation   : Safety-Field A* (planned)
  L3 Guidance     : LOS line-of-sight tracking
  L4 Control      : Nomoto + PID (planned)
  L5 Visualization: ECDIS-grade chart
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import osmnx as ox
from rasterio import features
from rasterio.transform import from_bounds
from scipy.interpolate import splprep, splev
import heapq, time, math, warnings, json
from scipy.ndimage import distance_transform_edt, binary_dilation
from shapely.geometry import box
from shapely.ops import polygonize, unary_union
from datetime import datetime

# ============================================
# 全局设置
# ============================================
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(
    page_title="NaviPilot · 智能船舶航迹规划",
    layout="wide",
    page_icon="⚓",
    initial_sidebar_state="expanded"
)

# ============================================
# ECDIS 暗色主题 CSS
# ============================================
# ============================================
# ECDIS 暗色主题 CSS
# ============================================
ECDIS_CSS = """
<style>
.stApp {
    background: linear-gradient(180deg, #0a1929 0%, #001e3c 100%);
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #001e3c 0%, #0a1929 100%);
    border-right: 1px solid #4FC3F744;
}
h1, h2, h3, h4, h5 { color: #4FC3F7 !important; }

.ecdis-status-bar {
    background: linear-gradient(90deg, rgba(10,25,41,0.95) 0%, rgba(0,30,60,0.95) 100%);
    border: 1px solid #4FC3F7;
    border-radius: 4px;
    padding: 12px 20px;
    margin-bottom: 20px;
    font-family: 'Courier New', 'Consolas', monospace;
    font-size: 13px;
    letter-spacing: 1px;
    display: flex; justify-content: space-between; align-items: center;
}
.ecdis-status-bar .brand { color: #FFB300; font-weight: bold; font-size: 15px; }
.ecdis-status-bar .label { color: #4FC3F7; }
.ecdis-status-bar .online { color: #00E676; font-weight: bold; }
.ecdis-status-bar .time { color: #4FC3F7; }

.navipilot-hero {
    color: #4FC3F7; font-size: 52px; font-weight: 700;
    margin: 10px 0 5px 0; letter-spacing: -1px;
}
.navipilot-subtitle {
    color: #ECEFF1; font-size: 18px; font-style: italic; margin-bottom: 4px;
}
.navipilot-tagline {
    color: #90A4AE; font-size: 13px; margin-bottom: 20px; letter-spacing: 1px;
}

[data-testid="stMetricValue"] {
    color: #FFB300 !important;
    font-family: 'Courier New', monospace !important;
    font-size: 28px !important;
}
[data-testid="stMetricLabel"] {
    color: #4FC3F7 !important;
    text-transform: uppercase;
    font-size: 11px !important;
    letter-spacing: 1.5px;
}

.stButton button {
    background: linear-gradient(90deg, #0277BD 0%, #01579B 100%);
    color: white;
    border: 1px solid #4FC3F7;
    font-weight: bold;
    letter-spacing: 2px;
    padding: 10px 20px;
}
.stButton button:hover {
    background: linear-gradient(90deg, #FFB300 0%, #FF8F00 100%);
    border: 1px solid #FFB300;
    color: #0a1929;
}

.stAlert { background-color: rgba(10, 25, 41, 0.6) !important; }
.stExpander { background-color: rgba(10, 25, 41, 0.4); border: 1px solid #4FC3F722; }
</style>
"""
st.markdown(ECDIS_CSS, unsafe_allow_html=True)

# ============================================
# 加载港口数据库
# ============================================
@st.cache_data
def load_ports():
    try:
        with open('config/ports.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict) and 'ports' in data:
            return data['ports']
        return data
    except FileNotFoundError:
        st.error("⚠️ 找不到 config/ports.json")
        st.stop()

PORTS = load_ports()
PORT_BY_LABEL = {p.get('name_cn', p.get('name_en', '?')): p for p in PORTS}
PORT_LABELS = list(PORT_BY_LABEL.keys())
PORT_TYPE_CN = {
    'passenger': '客运港',
    'fishing': '渔港',
    'commercial': '商港',
    'industrial': '工业港',
}

# ============================================
# 顶部 ECDIS 状态栏 + 主标题
# ============================================
st.markdown(f"""
<div class="ecdis-status-bar">
    <span><span class="brand">⚓ NaviPilot</span> <span class="label">│ 智能船舶航迹规划与制导系统 v2.0</span></span>
    <span class="online">● 系统在线</span>
    <span class="time">{datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")} 世界时</span>
</div>

<div class="navipilot-hero">⚓ NaviPilot</div>
<div class="navipilot-subtitle">面向自主船舶的航线规划、LOS 制导与运动控制演示平台</div>
<div class="navipilot-tagline">安全航线规划 · 动态轨迹跟踪 · 电子海图可视化</div>
""", unsafe_allow_html=True)

# ==========================================
# 1. 极速地理引擎 (保持不变)
# ==========================================
LAND_BUFFER_CELLS = 3
MIN_LAND_AREA_DEG2 = 1e-8


def _iter_geometry_parts(geom, allowed_types):
    """Yield geometry parts by type, flattening Multi* and GeometryCollection objects."""
    if geom is None or geom.is_empty:
        return
    if geom.geom_type in allowed_types:
        yield geom
        return
    if hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from _iter_geometry_parts(part, allowed_types)


def _polygonize_coastlines(coastline_geoms, bbox_geom):
    """
    OSM coastlines are usually LineString/MultiLineString, not land polygons.
    Polygonizing them keeps islands from being treated as open water.
    """
    if not coastline_geoms:
        return []
    try:
        linework = unary_union(coastline_geoms)
        coast_polys = []
        for poly in polygonize(linework):
            clipped = poly.intersection(bbox_geom)
            for part in _iter_geometry_parts(clipped, {"Polygon"}):
                if part.area >= MIN_LAND_AREA_DEG2:
                    coast_polys.append(part)
        return coast_polys
    except Exception:
        return []


@st.cache_resource(show_spinner=False)
def get_gis_engine(s_lon, s_lat, e_lon, e_lat):
    class FastGIS:
        def __init__(self, s_lon, s_lat, e_lon, e_lat):
            margin = 0.2  
            self.west, self.east = min(s_lon, e_lon) - margin, max(s_lon, e_lon) + margin
            self.south, self.north = min(s_lat, e_lat) - margin, max(s_lat, e_lat) + margin
            self.GRID_W = 2500
            self.GRID_H = 2500

            self.used_tile_fallback = False
            self.data_warning = ""

            self.transform = from_bounds(self.west, self.south, self.east, self.north, self.GRID_W, self.GRID_H)

            # OSM 的岛屿边界大量以 natural=coastline 线要素存在。
            # 如果只栅格化 Polygon, 岛体内部会被误当成水域, A* 就会走直线穿岛。
            tags = {
                'natural': ['coastline', 'land', 'wood', 'scrub', 'bare_rock', 'wetland'],
                'place': ['island', 'islet', 'archipelago'],
                'landuse': ['residential', 'industrial', 'commercial', 'forest', 'military']
            }
            ox.settings.use_cache = True
            ox.settings.cache_folder = 'cache'
            ox.settings.timeout = 300 
            try:
                gdf = ox.features_from_bbox(bbox=(self.west, self.south, self.east, self.north), tags=tags)
                if not gdf.empty:
                    gdf = gdf.dropna(subset=['geometry'])
                    gdf = gdf[gdf.geometry.is_valid]
            except Exception:
                gdf = None

            # 1. 统一在 if/else 中决定 binary_grid 的栅格状态
            if gdf is None or gdf.empty:
                self.binary_grid = np.zeros((self.GRID_H, self.GRID_W), dtype=np.uint8)
                self.land_ratio = 0.0
                self.coastline_count = 0
                self.coastline_polygon_count = 0
            else:
                # 排除水体特征(防止 natural=water 等被当作陆地), 但必须保留 coastline。
                if 'natural' in gdf.columns:
                    gdf = gdf[~gdf['natural'].isin(['water', 'bay', 'strait'])]
                if 'water' in gdf.columns:
                    gdf = gdf[gdf['water'].isna()]

                bbox_geom = box(self.west, self.south, self.east, self.north)
                land_polygons = []
                coastline_lines = []

                for _, row in gdf.iterrows():
                    geom = row.geometry
                    if geom is None or geom.is_empty:
                        continue
                    if row.get('natural') == 'coastline':
                        coastline_lines.extend(_iter_geometry_parts(geom, {'LineString', 'LinearRing'}))
                        continue
                    land_polygons.extend(_iter_geometry_parts(geom, {'Polygon'}))

                coastline_polygons = _polygonize_coastlines(coastline_lines, bbox_geom)
                land_shapes = [(geom, 1) for geom in (land_polygons + coastline_polygons)
                               if geom is not None and not geom.is_empty]
                coastline_shapes = [(geom, 1) for geom in coastline_lines
                                    if geom is not None and not geom.is_empty]

                self.coastline_count = len(coastline_lines)
                self.coastline_polygon_count = len(coastline_polygons)

                if not land_shapes and not coastline_shapes:
                    self.binary_grid = np.zeros((self.GRID_H, self.GRID_W), dtype=np.uint8)
                else:
                    land_grid = np.zeros((self.GRID_H, self.GRID_W), dtype=np.uint8)
                    if land_shapes:
                        land_grid = features.rasterize(
                            land_shapes,
                            out_shape=(self.GRID_H, self.GRID_W),
                            transform=self.transform,
                            fill=0,
                            all_touched=True,
                        ).astype(np.uint8)

                    # 海岸线同时作为硬边界栅格化, 弥补 polygonize 在 bbox 边缘闭合失败的情况。
                    if coastline_shapes:
                        coast_grid = features.rasterize(
                            coastline_shapes,
                            out_shape=(self.GRID_H, self.GRID_W),
                            transform=self.transform,
                            fill=0,
                            all_touched=True,
                        ).astype(np.uint8)
                        land_grid = np.maximum(land_grid, coast_grid)

                    if np.any(land_grid == 1):
                        land_grid = binary_dilation(
                            land_grid.astype(bool),
                            iterations=LAND_BUFFER_CELLS
                        ).astype(np.uint8)
                    self.binary_grid = land_grid

                self.land_ratio = float(np.mean(self.binary_grid == 1))

            if self.land_ratio < 0.002:
                fallback_grid = self._build_tile_fallback(s_lon, s_lat, e_lon, e_lat)
                if fallback_grid is not None and np.any(fallback_grid == 1):
                    self.binary_grid = fallback_grid
                    self.GRID_H, self.GRID_W = self.binary_grid.shape
                    self.transform = from_bounds(self.west, self.south, self.east, self.north, self.GRID_W, self.GRID_H)
                    self.land_ratio = float(np.mean(self.binary_grid == 1))
                    self.used_tile_fallback = True
                else:
                    self.data_warning = "OSM land mask is sparse and tile fallback was unavailable."

            def haversine(lon1, lat1, lon2, lat2):
                R = 6371.0
                a = math.sin(math.radians(lat2 - lat1) / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(math.radians(lon2 - lon1) / 2)**2
                return 2 * R * math.asin(math.sqrt(a))

            w_km = haversine(self.west, self.south, self.east, self.south)
            self.resolution_meters = (w_km * 1000) / max(self.GRID_W, 1)
            
            # 2. 搬到 if/else 外面（12个空格缩进），并安全地处理全水域逻辑
            if np.any(self.binary_grid == 1):
                self.dist_field = distance_transform_edt(self.binary_grid == 0).astype(np.float32)
            else:
                self.dist_field = np.full((self.GRID_H, self.GRID_W), 9999.0, dtype=np.float32)

        def _build_tile_fallback(self, s_lon, s_lat, e_lon, e_lat):
            try:
                from core.map_engine import fetch_map, process_map
                img, map_tl, map_br = fetch_map((s_lon, s_lat), (e_lon, e_lat))
                grid, _ = process_map(img)
                if grid is None or not np.any(grid == 1):
                    return None
                self.west, self.north = map_tl
                self.east, self.south = map_br
                if np.any(grid == 1):
                    grid = binary_dilation(grid.astype(bool), iterations=LAND_BUFFER_CELLS).astype(np.uint8)
                return grid.astype(np.uint8)
            except Exception as exc:
                self.data_warning = f"Tile fallback failed: {exc}"
                return None

        def geo_to_grid(self, lon, lat):
            c = int((lon - self.west) / (self.east - self.west) * (self.GRID_W - 1))
            r = int((self.north - lat) / (self.north - self.south) * (self.GRID_H - 1))
            return (max(0, min(self.GRID_H - 1, r)), max(0, min(self.GRID_W - 1, c)))

        def grid_to_geo(self, r, c):
            lon = self.west + c / (self.GRID_W - 1) * (self.east - self.west)
            lat = self.north - r / (self.GRID_H - 1) * (self.north - self.south)
            return lon, lat
    
    return FastGIS(s_lon, s_lat, e_lon, e_lat)

# ==========================================
# 2. A* 路径规划 (保持不变)
# ==========================================
def _line_safe(p1, p2, grid):
    """Bresenham 算法:检查从 p1 到 p2 的直线段是否完全在水域"""
    r1, c1 = p1
    r2, c2 = p2
    h, w = grid.shape
    n = max(abs(r2 - r1), abs(c2 - c1))
    if n == 0: return True
    for t in range(n + 1):
        f = t / n
        r = int(round(r1 + (r2 - r1) * f))
        c = int(round(c1 + (c2 - c1) * f))
        if not (0 <= r < h and 0 <= c < w): return False
        if grid[r, c] == 1: return False  # 撞陆
    return True


def shortcut_path(path, grid, max_skip=20):
    """
    字符串牵引算法 (String-Pulling):
    模拟拉紧绳子——能直接连两点就跳过中间所有点。
    迭代到无可优化点为止。专治多余结构性拐角。
    """
    if len(path) < 3: return path
    current = list(path)
    for _ in range(30):  # 最多 30 轮
        new_path = [current[0]]
        i = 0
        n = len(current)
        while i < n - 1:
            # 从最远可达点开始尝试,找到能直连的最远 j
            best_j = i + 1
            j_max = min(i + max_skip, n - 1)
            for j in range(j_max, i, -1):
                if _line_safe(current[i], current[j], grid):
                    best_j = j
                    break
            new_path.append(current[best_j])
            i = best_j
        if len(new_path) >= len(current):
            break  # 已收敛
        current = new_path
    return current

def chaikin_smooth(points, iterations=2):
    """Chaikin 角点切割算法:把尖角切成柔和的弧线,符合船舶转向半径"""
    pts = [(float(p[0]), float(p[1])) for p in points]
    for _ in range(iterations):
        if len(pts) < 3: break
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            q = (0.75 * p1[0] + 0.25 * p2[0], 0.75 * p1[1] + 0.25 * p2[1])
            r = (0.25 * p1[0] + 0.75 * p2[0], 0.25 * p1[1] + 0.75 * p2[1])
            new_pts.extend([q, r])
        new_pts.append(pts[-1])
        pts = new_pts
    return [(int(round(p[0])), int(round(p[1]))) for p in pts]


def path_is_safe(path, binary_grid):
    """路径安全校验:路径点和相邻线段都不能穿过陆地"""
    h, w = binary_grid.shape
    for r, c in path:
        if not (0 <= r < h and 0 <= c < w): return False
        if binary_grid[r, c] == 1: return False
    for p1, p2 in zip(path[:-1], path[1:]):
        if not _line_safe(p1, p2, binary_grid):
            return False
    return True


def plan_route_fast(gis, s_lon, s_lat, e_lon, e_lat):
    def get_directional_water(lon1, lat1, lon2, lat2):
        r1, c1 = gis.geo_to_grid(lon1, lat1)
        r2, c2 = gis.geo_to_grid(lon2, lat2)
        steps = max(abs(r2 - r1), abs(c2 - c1))
        if steps == 0: return r1, c1
        for i in range(steps + 1):
            r = int(r1 + (r2 - r1) * (i / steps))
            c = int(c1 + (c2 - c1) * (i / steps))
            if 0 <= r < gis.GRID_H and 0 <= c < gis.GRID_W:
                if gis.binary_grid[r, c] == 0: return r, c
        return r1, c1

    start_node = get_directional_water(s_lon, s_lat, e_lon, e_lat)
    end_node   = get_directional_water(e_lon, e_lat, s_lon, s_lat) 

    if gis.binary_grid[start_node[0], start_node[1]] == 1 or gis.binary_grid[end_node[0], end_node[1]] == 1:
        return None, 0, 0, None, None

    moves = [(-1,0, 1.0), (1,0, 1.0), (0,-1, 1.0), (0,1, 1.0), 
             (-1,-1, 1.414), (-1,1, 1.414), (1,-1, 1.414), (1,1, 1.414)]

    g_score = {start_node: 0.0}
    parent = {start_node: None}
    heap = [(math.hypot(start_node[0]-end_node[0], start_node[1]-end_node[1]), start_node)]
    closed = set()
    nodes_exp = 0
    t0 = time.time()
    raw_path = []

    while heap:
        _, cur = heapq.heappop(heap)
        if cur in closed: continue
        closed.add(cur)
        nodes_exp += 1
        cr, cc = cur
        if cur == end_node:
            while cur is not None:
                raw_path.append(cur)
                cur = parent[cur]
            raw_path.reverse()
            break
        for dr, dc, b_cost in moves:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < gis.GRID_H and 0 <= nc < gis.GRID_W): continue
            if gis.binary_grid[nr, nc] == 1: continue
            if dr != 0 and dc != 0:
                if gis.binary_grid[cr + dr, cc] == 1 or gis.binary_grid[cr, cc + dc] == 1:
                    continue
            if (nr, nc) in closed: continue
            
            
            d_coast = gis.dist_field[nr, nc]
            
            
            safety_cost = 0.72 / (d_coast + 1.0)
                
            tg = g_score[cur] + b_cost + safety_cost
            if tg < g_score.get((nr, nc), 1e18):
                g_score[(nr, nc)] = tg
                parent[(nr, nc)] = cur
                heapq.heappush(heap, (tg + math.hypot(nr-end_node[0], nc-end_node[1]), (nr, nc)))

    elapsed = time.time() - t0
    if not raw_path: return None, elapsed, nodes_exp, start_node, end_node

    
    pulled = shortcut_path(raw_path, gis.binary_grid, max_skip=25)

    final_path = pulled  # 默认:即使后续平滑全失败,牵引后的路径就已经比原来好得多

    if len(pulled) >= 4:
        pr = np.array([p[0] for p in pulled])
        pc = np.array([p[1] for p in pulled])
        
        # ② + ③:多级平滑回退
        for s_factor, chaikin_iter in [(8.0, 4), (5.0, 3), (3.0, 2), (1.5, 1)]:
            try:
                k = min(3, len(pr) - 1)
                tck, _ = splprep([pc, pr], s=len(pr) * s_factor, k=k)
                n_smooth = 600
                sc_sm, sr_sm = splev(np.linspace(0, 1, n_smooth), tck)
                smoothed = [(int(round(r)), int(round(c))) for r, c in zip(sr_sm, sc_sm)]
                if chaikin_iter > 0:
                    smoothed = chaikin_smooth(smoothed, chaikin_iter)
                if path_is_safe(smoothed, gis.binary_grid):
                    final_path = smoothed
                    break
            except Exception:
                continue

    return final_path, elapsed, nodes_exp, start_node, end_node


# ==========================================
# 3. LOS 制导仿真
# ==========================================
def simulate_los(path_rc, ship_speed_knots, ship_length_m, grid_res, use_nomoto=True,
                 max_rudder_deg=15.0, rudder_rate_deg=3.0,
                 pd_kp=1.2, pd_kd=15.0,
                 wind_speed_ms=5.0, wave_height_m=0.8,
                 current_speed_knots=0.3):
    """
    LOS 视线制导仿真
    use_nomoto=True : L4 Nomoto 动力学 + PD 舵角控制
    use_nomoto=False: L3 纯运动学 (P-Controller)
    """
    if not path_rc or len(path_rc) < 2: return [], 0, {}
    U = ship_speed_knots * 0.5144
    dt = 2.0
    L_os = max(ship_length_m * 3.5, 250.0)
    r0, c0 = path_rc[0]
    wp_m = [((c - c0) * grid_res, (r - r0) * grid_res) for r, c in path_rc]
    x, y = 0.0, 0.0
    psi = np.arctan2(wp_m[1][1] - y, wp_m[1][0] - x)
    sim_rc = [(r0, c0)]
    wp_idx = 1
    t_sim = 0
    
    # Nomoto 船舶参数 (典型商船)
    T_nom = 25.0          # 时间常数 (s) — 越大越"笨重"
    K_nom = 0.3           # 回转增益 — 越大越"灵活"
    delta_max = np.radians(max_rudder_deg)
    delta_rate = np.radians(rudder_rate_deg)
    
    # 【修复：工业级 PD 控制器参数】
    Kp, Kd = pd_kp, pd_kd
    current_speed = current_speed_knots * 0.5144
    current_dir = np.radians(35.0)
    
    # 动力学状态
    r_yaw = 0.0       # 回转角速度 (rad/s)
    delta = 0.0       # 当前舵角 (rad)
    
    # 运动学参数 (fallback)
    max_r_kin = np.radians(2.5)  # 运动学最大转向率
    
    # 🚨 就是这里！补回了遥测字典的初始化
    # 遥测
    telem = {'time': [0], 'heading_deg': [np.degrees(psi) % 360],
             'turn_rate': [0.0], 'heading_error': [0.0], 'rudder_deg': [0.0]}
    
    while wp_idx < len(wp_m):
        tx, ty = wp_m[wp_idx]
        dist_to_wp = math.hypot(tx - x, ty - y)
        if dist_to_wp < L_os and wp_idx < len(wp_m) - 1:
            wp_idx += 1
            tx, ty = wp_m[wp_idx]
        psi_d = np.arctan2(ty - y, tx - x)
        e_psi = (psi_d - psi + np.pi) % (2 * np.pi) - np.pi
        
        if use_nomoto:
            # ⭐ L4: 工业级 PD 自动舵控制器
            # 使用基于测量的微分 (Derivative on Measurement)，直接取角速度负值
            deriv_e = -r_yaw 
            
            delta_cmd = Kp * e_psi + Kd * deriv_e
            
            # 操舵速率限制 (舵机不能瞬间到位)
            delta_change = np.clip(delta_cmd - delta, -delta_rate * dt, delta_rate * dt)
            delta += delta_change
            delta = np.clip(delta, -delta_max, delta_max)
            
            # ⭐ L4: Nomoto 1阶船舶动力学
            r_yaw += (K_nom * delta - r_yaw) / T_nom * dt
            yaw_disturbance = np.radians(0.002 * wind_speed_ms + 0.015 * wave_height_m) * math.sin(t_sim / 35.0)
            psi += (r_yaw + yaw_disturbance) * dt
        else:
            # L3: 纯运动学
            r_turn = np.clip(e_psi * 0.15, -max_r_kin, max_r_kin)
            yaw_disturbance = np.radians(0.002 * wind_speed_ms + 0.015 * wave_height_m) * math.sin(t_sim / 35.0)
            psi += (r_turn + yaw_disturbance) * dt
            r_yaw = r_turn
            delta = np.clip(r_turn * 10, -delta_max, delta_max)
            
        x += (U * np.cos(psi) + current_speed * np.cos(current_dir)) * dt
        y += (U * np.sin(psi) + current_speed * np.sin(current_dir)) * dt
        t_sim += dt
        sim_rc.append((y / grid_res + r0, x / grid_res + c0))
        
        # 记录遥测数据
        telem['time'].append(t_sim)
        telem['heading_deg'].append(np.degrees(psi) % 360)
        telem['turn_rate'].append(np.degrees(r_yaw))
        telem['heading_error'].append(np.degrees(e_psi))
        telem['rudder_deg'].append(np.degrees(delta))
        
        if wp_idx == len(wp_m) - 1 and dist_to_wp < L_os * 0.8: break
        if t_sim > 36000: break
        
    return sim_rc, t_sim, telem
# ==========================================
# 4. 侧边栏
# ==========================================
if 'voyage' not in st.session_state:
    st.session_state.voyage = None

with st.sidebar:
    st.markdown("### 🌐 航次计划")
    
    departure = st.selectbox("🛫 起航港", options=PORT_LABELS, index=0, key="dep")
    destination = st.selectbox("🏁 目的港", options=PORT_LABELS, 
                               index=min(1, len(PORT_LABELS)-1), key="dst")
    
    s_port = PORT_BY_LABEL[departure]
    d_port = PORT_BY_LABEL[destination]
    s_lon, s_lat = s_port['lon'], s_port['lat']
    e_lon, e_lat = d_port['lon'], d_port['lat']
    
    if departure == destination:
        st.warning("⚠️ 起航港与目的港相同")
    
    with st.expander("📋 港口详情"):
        for label, port in [("🛫", s_port), ("🏁", d_port)]:
            st.markdown(f"**{label} {port.get('name_cn', '?')}**")
            if 'type' in port: st.caption(f"类型: {PORT_TYPE_CN.get(port['type'], port['type'])}")
            if 'max_draft' in port: st.caption(f"最大吃水: {port['max_draft']} m")
            if 'description' in port: st.caption(f"_{port['description']}_")
            st.markdown("---")
    
    st.markdown("### 🚢 船舶参数")
    ship_length = st.slider("📐 船长 (m)", 20.0, 400.0, 150.0, step=10.0)
    ship_width = st.slider("↔️ 船宽 B (m)", 5.0, 60.0, 22.0, step=1.0)
    ship_draft = st.slider("⚓ 吃水 T (m)", 1.0, 15.0, 4.5, step=0.5)
    ship_speed = st.slider("⚡ 设计航速 (节)", 5.0, 25.0, 14.0, step=1.0)
    use_nomoto = st.checkbox("启用 Nomoto 船舶动力学", value=True)

    with st.expander("🧭 舵机与控制参数", expanded=True):
        max_rudder = st.slider("最大舵角 δmax (°)", 5.0, 35.0, 15.0, step=1.0)
        rudder_rate = st.slider("操舵速率 (°/s)", 0.5, 8.0, 3.0, step=0.5)
        pd_kp = st.slider("比例增益 Kp", 0.2, 3.0, 1.2, step=0.1)
        pd_kd = st.slider("微分增益 Kd", 0.0, 30.0, 15.0, step=1.0)

    with st.expander("🌊 环境参数", expanded=True):
        wind_speed = st.slider("风速 (m/s)", 0.0, 25.0, 5.0, step=0.5)
        wave_height = st.slider("浪高 (m)", 0.0, 6.0, 0.8, step=0.1)
        current_speed = st.slider("流速 (节)", 0.0, 3.0, 0.3, step=0.1)

    if st.session_state.voyage and st.session_state.voyage.get('telem'):
        tel_side = st.session_state.voyage['telem']
        if tel_side.get('time'):
            last_rudder = tel_side.get('rudder_deg', [0])[-1]
            last_heading = tel_side.get('heading_deg', [0])[-1]
            avg_heading_error = np.mean(np.abs(tel_side.get('heading_error', [0])))
            with st.expander("📡 当前遥测摘要", expanded=False):
                st.caption(f"当前航向: {last_heading:.1f}°")
                st.caption(f"当前舵角: {last_rudder:.1f}°")
                st.caption(f"平均航向误差: {avg_heading_error:.1f}°")
                st.caption(f"控制模式: {'Nomoto + PD' if use_nomoto else '纯运动学'}")
    
    st.markdown("")
    run = st.button("🚀  开始航线规划", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🏗️ 系统架构")
    st.caption("""
**L1** ── 地理数据 · OSM/栅格化  
**L2** ── 航线规划 · 安全势场 A*
**L3** ── 制导跟踪 · LOS 前视  
**L4** ── 运动控制 · Nomoto + PD
**L5** ── 可视化 · 电子海图  
    """)

# ==========================================
# 5. ECDIS 海图渲染函数 (复用于静态 + 动画)
# ==========================================
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Affine2D

def render_folium_map(voyage, gis):
    """渲染交互式 Folium 地图"""
    import folium
    s_port, d_port = voyage['s_port'], voyage['d_port']
    center_lat = (voyage['s_lat'] + voyage['e_lat']) / 2
    center_lon = (voyage['s_lon'] + voyage['e_lon']) / 2
    m = folium.Map(location=[center_lat, center_lon], zoom_start=12,
                   tiles='CartoDB positron')
    
    # A* 参考线
    if voyage['path']:
        astar_coords = [gis.grid_to_geo(r, c) for r, c in voyage['path']]
        astar_latlon = [(lat, lon) for lon, lat in astar_coords]
        folium.PolyLine(astar_latlon, color='#4FC3F7', weight=2, opacity=0.6,
                        dash_array='8', tooltip='A* 安全航线').add_to(m)
    
    # LOS 轨迹
    if voyage['sim_path']:
        los_coords = [gis.grid_to_geo(r, c) for r, c in voyage['sim_path']]
        los_latlon = [(lat, lon) for lon, lat in los_coords]
        folium.PolyLine(los_latlon, color='#FF6F00', weight=4, opacity=0.9,
                        tooltip='LOS 跟踪轨迹').add_to(m)
    
    # 港口标记
    folium.Marker([voyage['s_lat'], voyage['s_lon']],
                  popup=f"起点: {s_port.get('name_cn','')}",
                  icon=folium.Icon(color='green', icon='anchor', prefix='fa')).add_to(m)
    folium.Marker([voyage['e_lat'], voyage['e_lon']],
                  popup=f"终点: {d_port.get('name_cn','')}",
                  icon=folium.Icon(color='red', icon='flag', prefix='fa')).add_to(m)
    
    return m
def render_ecdis_chart(gis, voyage, ship_pos=None, ship_heading=0, ship_trail=None):
    """渲染 ECDIS 海图。若提供 ship_pos,叠加实时船舶图层。"""
    C_WATER='#0a1929'; C_LAND='#1e3a5f'; C_GRID='#4FC3F7'
    C_ASTAR='#4FC3F7'; C_LOS='#FF6F00'; C_START='#00E676'
    C_END='#FF1744'; C_TITLE='#FFB300'
    C_SHIP='#FFB300'; C_TRAIL='#FFC107'
    
    ecdis_cmap = ListedColormap([C_WATER, C_LAND])
    aspect_ratio = 1.0 / math.cos(math.radians((gis.south + gis.north) / 2))
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=C_WATER)
    ax.set_facecolor(C_WATER)
    
    ext = [gis.west, gis.east, gis.south, gis.north]
    
    # ⭐ 水深着色:用距离场模拟海洋深浅层次 (已严格对齐到 4 个空格缩进)
    depth_color = np.zeros((*gis.binary_grid.shape, 4))
    water_mask = gis.binary_grid == 0
    land_mask = gis.binary_grid == 1
    
    # 水域:越深越亮,越浅越暗
    if hasattr(gis, 'dist_field'):
        d_norm = np.clip(gis.dist_field / (gis.dist_field.max() + 1e-6), 0, 1)
        depth_color[water_mask, 0] = 0.04 + d_norm[water_mask] * 0.10   # R
        depth_color[water_mask, 1] = 0.10 + d_norm[water_mask] * 0.18   # G
        depth_color[water_mask, 2] = 0.16 + d_norm[water_mask] * 0.30   # B
        depth_color[water_mask, 3] = 1.0
    else:
        depth_color[water_mask] = [0.04, 0.10, 0.16, 1.0]
        
    # 陆地
    depth_color[land_mask] = [0.12, 0.23, 0.37, 1.0]
    ax.imshow(depth_color, origin='upper', aspect=aspect_ratio, extent=ext)
    
    # 海岸线轮廓
    ax.contour(gis.binary_grid, levels=[0.5], colors=['#4FC3F7'], linewidths=0.6,
               extent=ext, origin='upper', alpha=0.7)
    
    path = voyage['path']
    sim_path = voyage['sim_path']
    s_port, d_port = voyage['s_port'], voyage['d_port']
    # ... 下面继续保留你原有的绘图逻辑 ...
    
    if path:
        geo_path = [gis.grid_to_geo(r, c) for r, c in path]
        ax.plot([g[0] for g in geo_path], [g[1] for g in geo_path],
                color=C_ASTAR, lw=1.6, ls='--', alpha=0.55,
                label="A* 安全航线")
        sim_geo = [gis.grid_to_geo(r, c) for r, c in sim_path]
        # 动画模式下淡化基线 LOS
        los_alpha = 0.35 if ship_pos is not None else 1.0
        ax.plot([g[0] for g in sim_geo], [g[1] for g in sim_geo],
                color=C_LOS, lw=2.4, alpha=los_alpha,
                label="LOS 跟踪轨迹")
        real_s, real_e = gis.grid_to_geo(*voyage['s_node']), gis.grid_to_geo(*voyage['e_node'])
        ax.plot([voyage['s_lon'], real_s[0]], [voyage['s_lat'], real_s[1]], color='#888', lw=1.0, ls=':')
        ax.plot([voyage['e_lon'], real_e[0]], [voyage['e_lat'], real_e[1]], color='#888', lw=1.0, ls=':')
    
    ax.plot(voyage['s_lon'], voyage['s_lat'], 'o', color=C_START, ms=15, mec='white', mew=2, zorder=10,
            label=f"起点 · {s_port.get('name_cn', '起航港')}")
    ax.plot(voyage['e_lon'], voyage['e_lat'], '^', color=C_END, ms=15, mec='white', mew=2, zorder=10,
            label=f"终点 · {d_port.get('name_cn', '目的港')}")
    
    # 🚢 实时船舶覆盖层
    if ship_pos is not None:
        if ship_trail and len(ship_trail) > 1:
            ax.plot([p[0] for p in ship_trail], [p[1] for p in ship_trail],
                    color=C_TRAIL, lw=4.0, alpha=0.95, zorder=15)
        # 旋转的船舶图标
        t = Affine2D().rotate(ship_heading - math.pi/2)
        ship_marker = MarkerStyle('^', transform=t)
        ax.plot(ship_pos[0], ship_pos[1], marker=ship_marker,
                color=C_SHIP, mec='white', mew=1.4, ms=15, zorder=25)
        # 脉冲环
        ax.plot(ship_pos[0], ship_pos[1], 'o', mfc='none', mec=C_SHIP, mew=1.1, ms=26, alpha=0.45, zorder=24)
    
    ax.set_xlabel("经度 (°E)", color=C_GRID, fontsize=9)
    ax.set_ylabel("纬度 (°N)", color=C_GRID, fontsize=9)
    ax.tick_params(colors=C_GRID, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(C_GRID); spine.set_linewidth(1.2)
    ax.grid(True, color=C_GRID, alpha=0.15, ls=':', lw=0.5)
    leg = ax.legend(loc='lower right', facecolor=C_WATER, edgecolor=C_GRID, 
                    labelcolor='white', framealpha=0.92, fontsize=9)
    leg.get_frame().set_linewidth(1.0)
    return fig


# ==========================================
# 6. 主视图 + 动画引擎
# ==========================================

if run:
    with st.spinner("🌍 正在执行：海图栅格化 → A* 航线规划 → LOS 制导仿真..."):
        gis = get_gis_engine(s_lon, s_lat, e_lon, e_lat)
        if getattr(gis, 'used_tile_fallback', False):
            st.info("OSM 海岸线数据较稀疏，已启用本地栅格水陆识别作为保底。")
        if getattr(gis, 'data_warning', ""):
            st.warning(gis.data_warning)
        path, elapsed, nodes, s_node, e_node = plan_route_fast(gis, s_lon, s_lat, e_lon, e_lat)
        sim_path, sim_time, telem = simulate_los(
            path, ship_speed, ship_length, gis.resolution_meters,
            use_nomoto=use_nomoto,
            max_rudder_deg=max_rudder,
            rudder_rate_deg=rudder_rate,
            pd_kp=pd_kp,
            pd_kd=pd_kd,
            wind_speed_ms=wind_speed,
            wave_height_m=wave_height,
            current_speed_knots=current_speed,
        )
    
    # 计算距离
    dist_path = total_dist = 0
    if path:
        sim_geo = [gis.grid_to_geo(r, c) for r, c in sim_path]
        real_s, real_e = gis.grid_to_geo(*s_node), gis.grid_to_geo(*e_node)
        def calc_dist(lon1, lat1, lon2, lat2):
            R = 6371.0; p1, p2 = math.radians(lat1), math.radians(lat2)
            a = math.sin(math.radians(lat2 - lat1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
            return 2 * R * math.asin(math.sqrt(a))
        dist_start = calc_dist(s_lon, s_lat, real_s[0], real_s[1])
        dist_path = sum(calc_dist(sim_geo[i][0], sim_geo[i][1], sim_geo[i+1][0], sim_geo[i+1][1]) for i in range(len(sim_geo)-1))
        dist_end = calc_dist(real_e[0], real_e[1], e_lon, e_lat)
        total_dist = dist_start + dist_path + dist_end
    
    st.session_state.voyage = {
        's_lon': s_lon, 's_lat': s_lat, 'e_lon': e_lon, 'e_lat': e_lat,
        's_port': s_port, 'd_port': d_port,
        'path': path, 'sim_path': sim_path,
        'sim_time': sim_time, 'elapsed': elapsed, 'nodes': nodes,
        's_node': s_node, 'e_node': e_node,
        'dist_path': dist_path, 'total_dist': total_dist,
        'telem': telem,
        'ship_cfg': {
            'length': ship_length, 'width': ship_width, 'draft': ship_draft,
            'speed': ship_speed, 'max_rudder': max_rudder,
            'rudder_rate': rudder_rate, 'use_nomoto': use_nomoto,
        },
        'env_cfg': {
            'wind_speed': wind_speed, 'wave_height': wave_height,
            'current_speed': current_speed,
        },
        'control_cfg': {'kp': pd_kp, 'kd': pd_kd},
    }

# 显示
if st.session_state.voyage is not None:
    v = st.session_state.voyage
    gis = get_gis_engine(v['s_lon'], v['s_lat'], v['e_lon'], v['e_lat'])
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        tab_ecdis, tab_map = st.tabs(["🗺️ 电子海图", "🌍 交互地图"])
        
        with tab_ecdis:
            chart_slot = st.empty()
            # 默认显示静态海图
            fig = render_ecdis_chart(gis, v)
            chart_slot.pyplot(fig); plt.close(fig)
            
            # 动画控制条
            ctrl_cols = st.columns([2, 1, 3])
            with ctrl_cols[0]:
                play = st.button("▶️  播放动态航行", use_container_width=True, key="play_btn")
            with ctrl_cols[1]:
                speed = st.selectbox("播放速度", ["1×", "2×", "4×"], index=1, key="speed_sel", label_visibility="collapsed")

        with tab_map:
            if v['path']:
                from streamlit_folium import st_folium
                fmap = render_folium_map(v, gis)
                st_folium(fmap, width=800, height=500, use_container_width=True)
            else:
                st.warning("暂无可显示航线，请先开始规划。")
    
    with col2:
        st.markdown("##### 📊  航行遥测")
        if v['path']:
            st.metric("规划耗时", f"{v['elapsed']*1000:.1f} ms")
            hours = int(v['sim_time'] // 3600)
            minutes = int((v['sim_time'] % 3600) // 60)
            st.metric("预计航行时间", f"{hours}小时 {minutes}分钟")
            st.metric("海上航程", f"{v['dist_path']:.2f} km")
            st.metric("港到港距离", f"{v['total_dist']:.2f} km")
            st.metric("搜索节点数", f"{v['nodes']:,}")
            ship_cfg = v.get('ship_cfg', {})
            env_cfg = v.get('env_cfg', {})
            control_cfg = v.get('control_cfg', {})
            with st.expander("🚢 船舶状态", expanded=True):
                st.caption(f"航速: {ship_cfg.get('speed', ship_speed):.1f} 节")
                st.caption(f"船长/船宽: {ship_cfg.get('length', ship_length):.0f} m / {ship_cfg.get('width', ship_width):.0f} m")
                st.caption(f"吃水: {ship_cfg.get('draft', ship_draft):.1f} m")
                st.caption(f"最大舵角: ±{ship_cfg.get('max_rudder', max_rudder):.1f}°")
                st.caption(f"操舵速率: {ship_cfg.get('rudder_rate', rudder_rate):.1f} °/s")
            with st.expander("🌊 环境与控制", expanded=True):
                st.caption(f"风速: {env_cfg.get('wind_speed', wind_speed):.1f} m/s")
                st.caption(f"浪高: {env_cfg.get('wave_height', wave_height):.1f} m")
                st.caption(f"流速: {env_cfg.get('current_speed', current_speed):.1f} 节")
                st.caption(f"PD: Kp={control_cfg.get('kp', pd_kp):.1f}, Kd={control_cfg.get('kd', pd_kd):.1f}")
            st.success("✅  制导已锁定")
            st.caption("L2 负责规划安全拓扑，L3 采用 LOS 前视跟踪，L4 通过 Nomoto + PD 控制舵角响应。")
        else:
            st.error("❌ 暂无可行航线，请调整港口或参数。")
    
    # 🎬 执行动画 (按下 PLAY 后)
    if play and v['sim_path'] and len(v['sim_path']) > 5:
        sim_geo = [gis.grid_to_geo(r, c) for r, c in v['sim_path']]
        speed_mult = int(speed.replace('×', ''))
        n_frames = max(20, 100 // speed_mult)
        indices = np.linspace(0, len(sim_geo)-1, n_frames).astype(int)
        
        heading = 0.0
        for i in indices:
            ship_pos = sim_geo[i]
            trail = sim_geo[max(0, i - 70):i+1]
            if i >= 3:
                prev = sim_geo[max(0, i-3)]
                dx = ship_pos[0] - prev[0]
                dy = ship_pos[1] - prev[1]
                if dx*dx + dy*dy > 1e-12:
                    heading = math.atan2(dy, dx)
            fig = render_ecdis_chart(gis, v, ship_pos=ship_pos, ship_heading=heading, ship_trail=trail)
            chart_slot.pyplot(fig); plt.close(fig)
            time.sleep(0.03)
        
        # 最终帧:船停在终点
        fig = render_ecdis_chart(gis, v, ship_pos=sim_geo[-1], ship_heading=heading, ship_trail=sim_geo[-70:])
        chart_slot.pyplot(fig); plt.close(fig)
        st.balloons()

    # ==========================================
    # 7. 遥测仪表盘 (Telemetry Dashboard)
    # ==========================================
    if v.get('telem') and v['telem'].get('time') and len(v['telem']['time']) > 5:
        st.markdown("---")
        st.markdown("##### 📈  制导性能曲线")
        
        tel = v['telem']
        t_arr = np.array(tel['time']) / 60.0  # 转分钟
        
        C_BG = '#0a1929'; C_LINE = '#4FC3F7'; C_WARN = '#FF6F00'
        
        fig_tel, axes = plt.subplots(1, 4, figsize=(16, 3.2), facecolor=C_BG)
        
        # (1) 航向角
        axes[0].plot(t_arr, tel['heading_deg'], color=C_LINE, lw=1.5)
        axes[0].set_title('航向角 ψ (°)', color='#FFB300', fontsize=10)
        axes[0].set_ylabel('度', color='#4FC3F7', fontsize=8)
        
        # (2) 转向率
        axes[1].plot(t_arr, tel['turn_rate'], color=C_WARN, lw=1.5)
        axes[1].axhline(y=2.5, color='#FF1744', ls='--', lw=0.8, alpha=0.6)
        axes[1].axhline(y=-2.5, color='#FF1744', ls='--', lw=0.8, alpha=0.6)
        axes[1].set_title('回转角速度 r (°/s)', color='#FFB300', fontsize=10)
        axes[1].set_ylabel('°/s', color='#4FC3F7', fontsize=8)
        
        # (3) 航向误差
        axes[2].plot(t_arr, tel['heading_error'], color='#00E676', lw=1.5)
        axes[2].axhline(y=0, color='#888', ls=':', lw=0.8)
        axes[2].set_title('航向误差 e_ψ (°)', color='#FFB300', fontsize=10)
        axes[2].set_ylabel('度', color='#4FC3F7', fontsize=8)
        # (4) 舵角
        axes[3].plot(t_arr, tel.get('rudder_deg', [0]*len(t_arr)), color='#E040FB', lw=1.5)
        rudder_limit = v.get('ship_cfg', {}).get('max_rudder', 15.0)
        axes[3].axhline(y=rudder_limit, color='#FF1744', ls='--', lw=0.8, alpha=0.6)
        axes[3].axhline(y=-rudder_limit, color='#FF1744', ls='--', lw=0.8, alpha=0.6)
        axes[3].set_title('舵角 δ (°)', color='#FFB300', fontsize=10)
        axes[3].set_ylabel('度', color='#4FC3F7', fontsize=8)
        
        for ax_t in axes:
            ax_t.set_facecolor(C_BG)
            ax_t.set_xlabel('时间 (min)', color='#4FC3F7', fontsize=8)
            ax_t.tick_params(colors='#4FC3F7', labelsize=7)
            ax_t.grid(True, color='#4FC3F7', alpha=0.12, ls=':')
            for sp in ax_t.spines.values():
                sp.set_color('#4FC3F7'); sp.set_linewidth(0.5)
        
        plt.tight_layout()
        st.pyplot(fig_tel); plt.close(fig_tel)
        
        # 性能摘要
        max_turn = max(abs(r) for r in tel['turn_rate'])
        avg_err = np.mean([abs(e) for e in tel['heading_error']])
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("最大回转角速度", f"{max_turn:.2f} °/s")
        sc2.metric("平均航向误差", f"{avg_err:.1f}°")
        sc3.metric("接近限幅次数", f"{sum(1 for r in tel['turn_rate'] if abs(r) > 2.4)}")

else:
    st.info("👈 请在左侧选择起航港和目的港，然后点击“开始航线规划”。")
