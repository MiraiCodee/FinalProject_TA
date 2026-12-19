import csv, math, os, sys, time
import numpy as np
from pymavlink import mavutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
R = importlib.import_module(os.environ.get('ROUTE_MODULE', 'route_sector0'))

CONN = "udpin:127.0.0.1:14560"
SPEED = float(__import__("os").environ.get("SPEED", "1.0"))  # m/s
LIMIT_MIN, LIMIT_MAX = R.LIMIT_MIN, R.LIMIT_MAX
K = 111320.0
os.makedirs(R.OUT, exist_ok=True)
CSV_PATH = f"{R.OUT}/sector_0_uav_trajectory.csv"
PNG_PATH = f"{R.OUT}/sector_0_planned_vs_actual.png"

# ---- GERBANG: geometri harus PASS sebelum menyentuh ArduPilot ----
if not R.validate_geometry():
    sys.exit("STATUS: FAIL. Tandan belum tegak lurus rute. Tidak lanjut ke ArduPilot.")

pts, seg = R.build_route()
SPAWN, ALT = R.SPAWN, R.ALT
M = mavutil.mavlink


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def seg_dist(p, a, b):
    p, a, b = np.array(p), np.array(a), np.array(b)
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


m = mavutil.mavlink_connection(CONN)
print("Menunggu heartbeat dari ArduCopter...")
m.wait_heartbeat()
print("Terhubung, sistem", m.target_system)


def set_interval(msg_id, hz):
    m.mav.command_long_send(m.target_system, m.target_component,
                            M.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)


set_interval(33, 10)   # GLOBAL_POSITION_INT
set_interval(30, 10)   # ATTITUDE
set_interval(42, 2)    # MISSION_CURRENT

gp = m.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=15)
if gp is None:
    sys.exit("Tidak ada GLOBAL_POSITION_INT. Tunggu GPS lock lalu coba lagi.")
lat0, lon0 = gp.lat / 1e7, gp.lon / 1e7
coslat = math.cos(math.radians(lat0))


def ll(x, y):   # x timur, y utara (world Gazebo) -> lat/lon
    return lat0 + (y - SPAWN[1]) / K, lon0 + (x - SPAWN[0]) / (K * coslat)


def set_param(name, value, tries=8):
    # kirim, tunggu PARAM_VALUE, ulangi sampai nilai terbaca balik sama
    for _ in range(tries):
        m.mav.param_set_send(m.target_system, 1,
                             name.encode(), value, M.MAV_PARAM_TYPE_REAL32)
        t_end = time.time() + 1.5
        while time.time() < t_end:
            r = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.3)
            if r is not None and str(r.param_id).strip("\x00") == name \
                    and abs(r.param_value - value) < 1e-3:
                print("  param %s = %g (terverifikasi)" % (name, r.param_value))
                return
    sys.exit("GAGAL set parameter %s=%g setelah %d percobaan. Misi dibatalkan." % (name, value, tries))


set_param("WP_SPD", SPEED)   # cm/s
set_param("WP_RADIUS_M", 2.0)       # m, radius penerimaan waypoint
set_param("WP_ACC", 2.0)                # m/s^2
set_param("WP_YAW_BEHAVIOR", 1)       # yaw menghadap waypoint berikutnya

items = [(M.MAV_CMD_NAV_WAYPOINT, M.MAV_FRAME_GLOBAL_INT, lat0, lon0, 0),               # seq 0 = home
         (M.MAV_CMD_NAV_TAKEOFF, M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, 0, 0, ALT)]      # seq 1
for (x, y) in pts[1:-1]:
    la, lo = ll(x, y)
    items.append((M.MAV_CMD_NAV_WAYPOINT, M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, la, lo, ALT))
la, lo = ll(*pts[-1])
items.append((M.MAV_CMD_NAV_LAND, M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, la, lo, 0))

def drain(sec):
    t_end = time.time() + sec
    while time.time() < t_end:
        m.recv_match(blocking=True, timeout=0.2)


m.mav.mission_clear_all_send(m.target_system, m.target_component)
drain(2.0)   # buang MISSION_ACK sisa dari perintah clear (penyebab misi kosong sebelumnya)
m.mav.mission_count_send(m.target_system, m.target_component, len(items))
sent, t_up = set(), time.time()
while len(sent) < len(items):
    req = m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST"], blocking=True, timeout=5)
    if req is None or time.time() - t_up > 30:
        sys.exit(f"Upload misi gagal: terkirim {len(sent)} dari {len(items)} item.")
    cmd, frame, la, lo, alt = items[req.seq]
    m.mav.mission_item_int_send(m.target_system, m.target_component, req.seq, frame, cmd,
                                0, 1, 0, 0, 0, 0, int(la * 1e7), int(lo * 1e7), alt)
    sent.add(req.seq)
ack = m.recv_match(type="MISSION_ACK", blocking=True, timeout=5)
if ack is None or ack.type != 0:
    sys.exit(f"Upload misi ditolak, ACK = {None if ack is None else ack.type}")

# verifikasi: baca ulang jumlah item langsung dari ArduPilot
m.mav.mission_request_list_send(m.target_system, m.target_component)
cnt = m.recv_match(type="MISSION_COUNT", blocking=True, timeout=5)
if cnt is None or cnt.count != len(items):
    sys.exit(f"Verifikasi misi gagal: ArduPilot melaporkan {None if cnt is None else cnt.count} item, seharusnya {len(items)}.")
print(f"Misi terverifikasi di ArduPilot: {cnt.count} item")


def set_mode(num):   # ArduCopter: GUIDED=4, AUTO=3, LOITER=5
    m.mav.command_long_send(m.target_system, m.target_component,
                            M.MAV_CMD_DO_SET_MODE, 0, 1, num, 0, 0, 0, 0, 0)


def wait_mode(num, timeout=8):
    t_end = time.time() + timeout
    while time.time() < t_end:
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1)
        if hb is not None and hb.type == M.MAV_TYPE_QUADROTOR and hb.custom_mode == num:
            return True
    return False


for _ in range(3):
    set_mode(4)
    if wait_mode(4):
        break
else:
    sys.exit("Gagal pindah ke mode GUIDED. Lihat console MAVProxy.")
print("Mode GUIDED aktif")

t0 = time.time()
while not m.motors_armed():
    m.mav.command_long_send(m.target_system, m.target_component,
                            M.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
    m.recv_match(type="HEARTBEAT", blocking=True, timeout=3)
    if time.time() - t0 > 90:
        sys.exit("Gagal arm. Lihat baris PreArm di console MAVProxy.")
print(f"ARMED. Takeoff ke {ALT:.1f} m...")
m.mav.command_long_send(m.target_system, m.target_component,
                        M.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, ALT)

rows, wp, att_yaw, att_roll, att_pitch, t_print, t_start = [], -1, 0.0, 0.0, 0.0, 0.0, time.time()
state, t_state, airborne, retries = "takeoff", time.time(), False, 0
try:
    while True:
        msg = m.recv_match(type=["GLOBAL_POSITION_INT", "ATTITUDE", "MISSION_CURRENT", "HEARTBEAT"],
                           blocking=True, timeout=2)
        now = time.time()
        if state == "takeoff" and now - t_state > float(os.environ.get("TAKEOFF_TIMEOUT", "1e9")):
            sys.exit("Tidak lepas landas dalam 40 detik. Lihat baris AP: di console MAVProxy.")
        if msg is None:
            continue
        t = msg.get_type()
        if t == "ATTITUDE":
            att_yaw = msg.yaw
            att_roll, att_pitch = msg.roll, msg.pitch
        elif t == "MISSION_CURRENT":
            wp = msg.seq
        elif t == "GLOBAL_POSITION_INT":
            x = SPAWN[0] + (msg.lon / 1e7 - lon0) * K * coslat
            y = SPAWN[1] + (msg.lat / 1e7 - lat0) * K
            z = msg.relative_alt / 1000.0
            yaw_enu = wrap(90.0 - math.degrees(att_yaw))     # 0 = +X (timur), sama dengan atan2(dy, dx)
            rows.append([round(now - t_start, 3), round(x, 3), round(y, 3), round(z, 3),
                         round(yaw_enu, 2), wp, msg.lat / 1e7, msg.lon / 1e7, msg.alt / 1000.0,
                         round(now, 3), round(math.degrees(att_roll), 2), round(math.degrees(att_pitch), 2)])
            if z > 1.0:
                airborne = True
            if state == "takeoff" and z >= 0.9 * ALT:
                print("Ketinggian tercapai. Memulai misi AUTO...")
                set_mode(3)
                state, t_state = "auto", now
            if not (LIMIT_MIN < x < LIMIT_MAX and LIMIT_MIN < y < LIMIT_MAX):
                set_mode(5)   # LOITER
                sys.exit(f"KELUAR BATAS SEKTOR (x={x:.1f}, y={y:.1f}). Mode LOITER. Ketik 'mode land' di MAVProxy.")
            if now - t_print > 2:
                t_print = now
                print(f"[{state}] wp={wp}  x={x:5.1f}  y={y:5.1f}  tinggi={z:4.1f} m  yaw={yaw_enu:6.1f}°")
        elif t == "HEARTBEAT" and msg.type == M.MAV_TYPE_QUADROTOR:
            armed = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
            if state == "auto" and msg.custom_mode != 3 and now - t_state > 3 and retries < 5:
                retries += 1
                print(f"Mode belum AUTO (mode={msg.custom_mode}), mengulang ({retries}/5)")
                set_mode(3)
                t_state = now
            if airborne and not armed:
                print("DISARMED setelah terbang. Misi selesai.")
                break
finally:
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "x", "y", "z", "yaw_enu_deg", "current_waypoint",
                    "latitude", "longitude", "altitude_msl", "epoch", "roll_deg", "pitch_deg"])
        w.writerows(rows)
    print("Trajectory disimpan:", CSV_PATH, f"({len(rows)} baris)")

# ---- EVALUASI: rencana vs aktual ----
if rows:
    xs = np.array([r[1] for r in rows])
    ys = np.array([r[2] for r in rows])
    P = np.array(pts)
    dev = np.array([min(seg_dist((x, y), P[i], P[i + 1]) for i in range(len(P) - 1))
                    for x, y in zip(xs, ys)])
    print("=" * 40)
    print("EVALUASI TRAJECTORY")
    print("=" * 40)
    print(f"Sampel               : {len(rows)}")
    print(f"RMSE posisi (xy)     : {math.sqrt(np.mean(dev ** 2)):.3f} m   (jarak ke garis rencana)")
    print(f"Deviasi maksimum     : {dev.max():.3f} m")
    for i in range(1, len(pts)):
        e = float(np.min(np.hypot(xs - pts[i][0], ys - pts[i][1])))
        print(f"Error waypoint WP{i}   : {e:.3f} m   (pendekatan terdekat)")
    print(f"Error titik mendarat : {math.hypot(xs[-1] - pts[-1][0], ys[-1] - pts[-1][1]):.3f} m")
    yerr = []
    for r in rows:
        i = r[5] - 2
        if 0 <= i < len(seg) and seg[i] == "lane":
            d = R.route_dir(pts, i)
            yerr.append(abs(wrap(r[4] - math.degrees(math.atan2(d[1], d[0])))))
    if yerr:
        print(f"Error yaw (lorong)   : median {np.median(yerr):.1f}°, maks {max(yerr):.1f}°")
    print("=" * 40)
    try:
        R.plot_sector(path=PNG_PATH, actual=(xs, ys))
    except Exception as e:
        print("Plot gagal:", e)
