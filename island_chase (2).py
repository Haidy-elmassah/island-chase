"""
island_chase.py - Island Chase: a hero chases a villain on a collapsing island.
Search algorithms (BFS, DFS, Greedy Best-First, A*) plan the catch.   CF321 Project 1

Run:
    pip install pygame
    python island_chase.py              -> open the game window
    python island_chase.py --compare    -> print the algorithm comparison table (no window)
    python island_chase.py --delay 3    -> collapse delay in ticks (8 late, 5 normal, 3 early)

Sections of this file:
    1. CONFIG        - names, victory message, sound (edit these)
    2. SEARCH        - problem definition + BFS, DFS, Greedy, A*, heuristic
    3. GAME          - Pygame window, characters, camera, controls
    4. MAIN          - command line entry point

State  = (row, col, emotion, time)      Cost = time ticks
Goal   = hero is in the same cell as the villain at the same tick
"""
import argparse
import heapq
import math
import os
import random
from collections import deque

try:
    import pygame
except ImportError:          # the search part and --compare work without pygame
    pygame = None

# =============================================================================
# 1. CONFIG (edit these)
# =============================================================================
# ===================== EDIT THESE =====================
HERO_NAME = "Hero"
VILLAIN_NAME = "Villain"
VICTORY_LINE = "{hero} defeated {villain}"      # first line shown on victory
VICTORY_MESSAGE = "You did it!"                 # second line (your own sentence)
VICTORY_SOUND = None                            # e.g. "victory.mp3" placed next to game.py
# ======================================================

# =============================================================================
# 2. SEARCH
# =============================================================================
MAP = [
    "V............FFFFF..............",
    ".............FFFFF..............",
    "...###.......FFFFF.......##.....",
    ".....FFFFF...FFFFF.......##.....",
    ".....FFFFF.....~................",
    ".....FFFFF.CC..~BB##............",
    ".....FFFFF.CC..~BB##.##.........",
    "...........CC..~.......CCCFF....",
    "............H..~.......CCCFF....",
    "...FFFF........~..CCCC#CCCFF....",
    "...FFFF........~..CCCC..........",
    "...FFFF........~..~~~~~~~~~~....",
    "...FFFF....BB..~..CCC...........",
    "...........BB..~..CCC...........",
    "...............~.....BB.....#...",
    "...............~.....BBBB.###...",
    "...BB........CC~.......BB.......",
    "...BB..FFF...CC~................",
    "...##..FFF.....................E",
    ".......FFF......................",
    "................................",
    "................................"
]
ROWS, COLS = len(MAP), len(MAP[0])
FEAR, CALM, COURAGE = 0, 1, 2
EMO_NAMES = ["FEAR", "CALM", "COURAGE"]
ZONE_EMO = {"F": FEAR, "C": CALM, "B": COURAGE}
MOVES = [("Up", -1, 0), ("Down", 1, 0), ("Left", 0, -1), ("Right", 0, 1), ("Wait", 0, 0)]
ALGOS = ["BFS", "DFS", "Greedy", "A*"]
INF = float("inf")


def find(ch):
    for r in range(ROWS):
        for c in range(COLS):
            if MAP[r][c] == ch:
                return (r, c)


class Island:
    """The world: map, villain's fixed path and the collapse schedule."""

    def __init__(self, delay=5):
        self.delay = delay
        self.hero_start = find("H")
        self.villain_start = find("V")
        self.exit = find("E")
        self.vpath = self._villain_path()
        self.T = len(self.vpath) - 1                  # tick when villain reaches the exit
        self.collapse = [[INF] * COLS for _ in range(ROWS)]
        for i, (r, c) in enumerate(self.vpath):
            self.collapse[r][c] = i + 1 + delay       # cell falls `delay` ticks after he leaves
        self.collapse[self.exit[0]][self.exit[1]] = INF
        self.initial = (self.hero_start[0], self.hero_start[1], CALM, 0)
        self._h = {}

    def _villain_path(self):
        q = deque([self.villain_start])
        parent = {self.villain_start: None}
        while q:
            u = q.popleft()
            if u == self.exit:
                break
            for _, dr, dc in MOVES[:4]:
                r, c = u[0] + dr, u[1] + dc
                if 0 <= r < ROWS and 0 <= c < COLS and MAP[r][c] != "#" and (r, c) not in parent:
                    parent[(r, c)] = u
                    q.append((r, c))
        path, p = [], self.exit
        while p is not None:
            path.append(p)
            p = parent[p]
        return path[::-1]

    def villain_at(self, t):
        return self.vpath[min(t, self.T)]

    def is_goal(self, s):
        return self.villain_at(s[3]) == (s[0], s[1])

    def successors(self, s):
        r0, c0, emo, t0 = s
        out = []
        for name, dr, dc in MOVES:
            r, c = r0 + dr, c0 + dc
            if not (0 <= r < ROWS and 0 <= c < COLS):
                continue
            ch = MAP[r][c]
            if ch == "#":
                continue
            dur = 2 if emo == FEAR else 1
            if ch == "~":
                if emo != COURAGE:
                    continue
                dur = 2
            t = t0 + dur
            if t > self.T or t >= self.collapse[r][c]:
                continue
            out.append((name, (r, c, ZONE_EMO.get(ch, emo), t)))
        return out

    def heuristic(self, s):
        """Earliest tick t' such that the villain's cell at t' is within Manhattan
        distance (t' - t). Admissible because every action takes >= 1 tick."""
        key = (s[0], s[1], s[3])
        if key in self._h:
            return self._h[key]
        v = 999
        for t in range(s[3], self.T + 1):
            p = self.villain_at(t)
            if abs(p[0] - s[0]) + abs(p[1] - s[1]) <= t - s[3]:
                v = t - s[3]
                break
        self._h[key] = v
        return v


def search(isl, kind):
    """kind in ALGOS. Returns dict(name, found, cost, expanded, path, actions, explored)."""
    start = (isl.initial, None, None)             # node = (state, parent_node, action)
    closed, explored, expanded = set(), set(), 0
    counter = 0
    if kind in ("BFS", "DFS"):
        frontier = deque([start])
    else:
        frontier = [(0, 0, start)]
    while frontier:
        if kind == "BFS":
            node = frontier.popleft()
        elif kind == "DFS":
            node = frontier.pop()
        else:
            node = heapq.heappop(frontier)[2]
        s = node[0]
        if s in closed:
            continue
        closed.add(s)
        explored.add((s[0], s[1]))
        expanded += 1
        if isl.is_goal(s):
            path, actions, n = [], [], node
            while n:
                path.append(n[0])
                if n[2]:
                    actions.append(n[2])
                n = n[1]
            return dict(name=kind, found=True, cost=s[3], expanded=expanded,
                        path=path[::-1], actions=actions[::-1], explored=explored)
        succ = isl.successors(s)
        if kind == "DFS":
            succ.reverse()
        for action, ns in succ:
            child = (ns, node, action)
            if kind in ("BFS", "DFS"):
                frontier.append(child)
            else:
                counter += 1
                h = isl.heuristic(ns)
                pri = ns[3] + h if kind == "A*" else h * 1000 + ns[3]
                heapq.heappush(frontier, (pri, counter, child))
    return dict(name=kind, found=False, cost=None, expanded=expanded, path=[],
                actions=[], explored=explored)


def compare(delay=5):
    isl = Island(delay)
    print("Island %dx%d | villain reaches exit at tick %d | collapse delay %d" % (COLS, ROWS, isl.T, delay))
    print("%-8s %-7s %-6s %-6s %s" % ("Algo", "Caught", "Cost", "Moves", "Nodes expanded"))
    for a in ALGOS:
        r = search(isl, a)
        print("%-8s %-7s %-6s %-6s %d" % (a, "yes" if r["found"] else "no", r["cost"],
                                         len(r["actions"]) if r["found"] else "-", r["expanded"]))


# =============================================================================
# 3. GAME
# =============================================================================
try:  # optional: correct Arabic text (pip install arabic-reshaper python-bidi)
    import arabic_reshaper
    from bidi.algorithm import get_display

    def fix(text):
        return get_display(arabic_reshaper.reshape(text))
except Exception:
    def fix(text):
        return text

TS = 48                                   # tile size in "world" pixels
SEA = (36, 110, 170)
BASE_COLORS = {"F": (47, 107, 63), "C": (154, 212, 95), "B": (107, 58, 36),
               "~": (47, 143, 208), "#": (107, 114, 128)}
PLAIN = (77, 154, 79)
EMO_COLORS = [(253, 230, 138), (187, 247, 208), (253, 186, 116)]
ALGO_COLORS = {"A*": (34, 197, 94), "Greedy": (245, 158, 11), "BFS": (56, 189, 248), "DFS": (168, 85, 247)}
SPEEDS = [("Slow", 1.1, 3.5), ("Medium", 0.6, 7.0), ("Fast", 0.22, 18.0)]   # name, tick seconds, move rate
DELAYS = [("Late", 8), ("Normal", 5), ("Early", 3)]


def clamp(v, a, b):
    return max(a, min(b, v))


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def build_map_surface():
    surf = pygame.Surface((COLS * TS, ROWS * TS))
    surf.fill(SEA)
    rng = random.Random(7)
    for r in range(ROWS):
        for c in range(COLS):
            ch = MAP[r][c]
            x, y = c * TS, r * TS
            base = BASE_COLORS.get(ch, PLAIN)
            j = rng.randint(-8, 8)
            pygame.draw.rect(surf, tuple(clamp(v + j, 0, 255) for v in base), (x, y, TS - 1, TS - 1))
            if ch == "F":
                for _ in range(3):
                    tx, ty = x + rng.randint(10, TS - 10), y + rng.randint(18, TS - 6)
                    pygame.draw.rect(surf, (90, 58, 30), (tx - 2, ty - 6, 4, 8))
                    pygame.draw.polygon(surf, (20, 83, 45), [(tx - 9, ty - 4), (tx + 9, ty - 4), (tx, ty - 22)])
                    pygame.draw.polygon(surf, (22, 101, 52), [(tx - 7, ty - 14), (tx + 7, ty - 14), (tx, ty - 30)])
            elif ch == "C":
                for i in range(7):
                    fx, fy = x + rng.randint(6, TS - 6), y + rng.randint(6, TS - 6)
                    pygame.draw.circle(surf, [(255, 111, 165), (255, 217, 61), (255, 255, 255), (199, 125, 255)][i % 4], (fx, fy), 3)
            elif ch == "B":
                cx, cy = x + TS // 2, y + TS // 2
                pygame.draw.circle(surf, (150, 70, 30), (cx, cy), 17)
                pygame.draw.polygon(surf, (255, 122, 26), [(cx, cy - 15), (cx + 10, cy), (cx, cy + 15), (cx - 10, cy)])
                pygame.draw.polygon(surf, (255, 190, 90), [(cx, cy - 15), (cx + 4, cy), (cx, cy + 15), (cx - 4, cy)])
            elif ch == "~":
                for k in range(3):
                    wy = y + 10 + k * 14
                    pygame.draw.arc(surf, (150, 210, 245), (x + 4, wy, 18, 8), 0, math.pi, 2)
                    pygame.draw.arc(surf, (150, 210, 245), (x + 24, wy + 3, 18, 8), 0, math.pi, 2)
            elif ch == "#":
                pygame.draw.polygon(surf, (88, 96, 108), [(x + 2, y + TS - 2), (x + TS // 2, y + 4), (x + TS - 2, y + TS - 2)])
                pygame.draw.polygon(surf, (248, 250, 252), [(x + TS // 2 - 9, y + 17), (x + TS // 2, y + 4), (x + TS // 2 + 9, y + 17)])
            elif ch == "E":
                pygame.draw.rect(surf, (103, 232, 249), (x + 12, y + 10, TS - 24, TS - 12))
                pygame.draw.rect(surf, (124, 74, 33), (x + 6, y + 6, 7, TS - 8))
                pygame.draw.rect(surf, (124, 74, 33), (x + TS - 13, y + 6, 7, TS - 8))
                pygame.draw.rect(surf, (124, 74, 33), (x + 4, y + 4, TS - 8, 7))
            else:
                for _ in range(4):
                    gx, gy = x + rng.randint(6, TS - 6), y + rng.randint(8, TS - 4)
                    pygame.draw.line(surf, (47, 125, 50), (gx, gy), (gx, gy - 6), 2)
    return surf


def make_melon(size=40):
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    cx, cy, rad = size // 2, size // 3, size // 2 - 2

    def half(radius, color):
        pts = [(cx + radius * math.cos(math.radians(a)), cy + radius * math.sin(math.radians(a))) for a in range(0, 181, 12)]
        pygame.draw.polygon(s, color, pts)
    half(rad, (60, 160, 60))
    half(rad - 3, (240, 235, 190))
    half(rad - 6, (235, 70, 90))
    for dx in (-8, 0, 8):
        pygame.draw.ellipse(s, (30, 20, 20), (cx + dx - 1, cy + 6, 3, 5))
    return s


def draw_hero(surf, x, y, s, t, moving, happy):
    y -= abs(math.sin(t * 12)) * s * 0.07 if moving else (abs(math.sin(t * 6)) * s * 0.2 if happy else 0)
    pygame.draw.ellipse(surf, (28, 70, 40), (x - s * .28, y + s * .22, s * .56, s * .16))
    pygame.draw.circle(surf, (75, 83, 32), (x, y), int(s * .30))                       # uniform
    pygame.draw.rect(surf, (47, 55, 22), (x - s * .2, y - s * .12, s * .4, s * .26))   # vest
    pygame.draw.circle(surf, (224, 172, 105), (x, y - s * .34), int(s * .17))          # head
    pygame.draw.ellipse(surf, (63, 74, 28), (x - s * .2, y - s * .56, s * .4, s * .26))  # helmet
    pygame.draw.circle(surf, (20, 20, 20), (int(x - s * .06), int(y - s * .33)), max(1, int(s * .02)))
    pygame.draw.circle(surf, (20, 20, 20), (int(x + s * .06), int(y - s * .33)), max(1, int(s * .02)))
    pygame.draw.line(surf, (17, 17, 17), (x + s * .18, y + s * .05), (x + s * .38, y - s * .22), max(2, int(s * .06)))
    if happy:
        pygame.draw.line(surf, (224, 172, 105), (x - s * .28, y - s * .05), (x - s * .38, y - s * .5), max(2, int(s * .07)))


def draw_villain(surf, x, y, s, t, moving, surrender):
    y -= abs(math.sin(t * 12)) * s * 0.07 if moving else 0
    pygame.draw.ellipse(surf, (28, 70, 40), (x - s * .28, y + s * .22, s * .56, s * .16))
    pygame.draw.polygon(surf, (127, 29, 29), [(x - s * .1, y - s * .15), (x + s * .1, y - s * .15), (x + s * .36, y + s * .3), (x - s * .36, y + s * .3)])
    pygame.draw.circle(surf, (17, 24, 39), (x, y), int(s * .27))
    pygame.draw.circle(surf, (198, 134, 66), (x, y - s * .32), int(s * .17))
    pygame.draw.circle(surf, (17, 17, 17), (x, y - s * .38), int(s * .18), 0, True, True, False, False)
    pygame.draw.polygon(surf, (17, 17, 17), [(x - s * .16, y - s * .46), (x - s * .1, y - s * .62), (x - s * .04, y - s * .48)])
    pygame.draw.polygon(surf, (17, 17, 17), [(x + s * .16, y - s * .46), (x + s * .1, y - s * .62), (x + s * .04, y - s * .48)])
    pygame.draw.circle(surf, (220, 38, 38), (int(x - s * .06), int(y - s * .31)), max(1, int(s * .025)))
    pygame.draw.circle(surf, (220, 38, 38), (int(x + s * .06), int(y - s * .31)), max(1, int(s * .025)))
    if surrender:
        pygame.draw.line(surf, (198, 134, 66), (x - s * .27, y), (x - s * .38, y - s * .55), max(2, int(s * .07)))
        pygame.draw.line(surf, (198, 134, 66), (x + s * .27, y), (x + s * .38, y - s * .55), max(2, int(s * .07)))


# ----------------------------------------------------------------------------
# The game
# ----------------------------------------------------------------------------
class Game:
    def __init__(self, delay=5):
        pygame.init()
        try:
            pygame.mixer.init()
        except Exception:
            pass
        self.W, self.H = 1180, 740
        self.screen = pygame.display.set_mode((self.W, self.H), pygame.RESIZABLE)
        pygame.display.set_caption("Island Chase - A* Search")
        face = "arial,tahoma,segoeui,dejavusans"
        self.font = pygame.font.SysFont(face, 16)
        self.small = pygame.font.SysFont(face, 13)
        self.big = pygame.font.SysFont(face, 28, bold=True)
        self.base = build_map_surface()
        self.melon = make_melon()
        self.scaled, self.scaled_z = None, None
        self.algo = "A*"
        self.speed = 1
        self.delay_i = next((i for i, (_, d) in enumerate(DELAYS) if d == delay), 1)
        self.zoom, self.cam, self.follow = 0.9, [COLS * TS / 2, ROWS * TS / 2], True
        self.dragging, self.show_explored = False, True
        self.clock = pygame.time.Clock()
        self.time = 0.0
        self.new_island()
        self.reset()

    # ---------- setup ----------
    def new_island(self):
        self.isl = Island(DELAYS[self.delay_i][1])
        self.table = [search(self.isl, a) for a in ALGOS]
        self.coll_cells = [(r, c) for r in range(ROWS) for c in range(COLS) if self.isl.collapse[r][c] != float("inf")]

    def reset(self):
        self.stop_sound()
        self.cur = self.isl.initial
        self.mode = "idle"            # idle / ai / manual / catching / won / lost
        self.path, self.ai_i, self.ai_t = [], 0, 0.0
        self.explored = set()
        self.fall = {cell: 0.0 for cell in self.coll_cells}
        self.hx, self.hy = self.isl.hero_start[1], self.isl.hero_start[0]
        self.vx, self.vy = self.isl.villain_start[1], self.isl.villain_start[0]
        self.hmove = self.vmove = False
        self.catch_t = 0.0
        self.confetti = []
        self.msg = "Press A: AI catches him   P: play yourself"

    def start_ai(self):
        self.reset()
        res = search(self.isl, self.algo)
        self.explored = res["explored"]
        if not res["found"]:
            self.msg = "No catch is possible: the villain always escapes."
            return
        self.path, self.ai_i, self.mode = res["path"], 1, "ai"
        self.msg = "%s: cost %d, %d nodes expanded, %d moves" % (self.algo, res["cost"], res["expanded"], len(res["actions"]))

    def start_manual(self):
        self.reset()
        self.mode = "manual"
        self.msg = "Your turn! Arrow keys move, Space waits."

    def after_move(self):
        if self.isl.is_goal(self.cur):
            self.mode, self.catch_t = "catching", 0.0
            self.msg = "Caught at tick %d!" % self.cur[3]
        elif self.cur[3] >= self.isl.T:
            self.mode = "lost"
            self.msg = "The villain escaped through the exit."

    def win(self):
        self.mode = "won"
        for _ in range(70):
            self.confetti.append(self.new_melon(True))
        if VICTORY_SOUND and os.path.exists(VICTORY_SOUND):
            try:
                pygame.mixer.music.load(VICTORY_SOUND)
                pygame.mixer.music.play(-1)
            except Exception:
                pass

    def stop_sound(self):
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

    def new_melon(self, anywhere=False):
        return [random.uniform(0, self.W), random.uniform(-self.H, 0) if anywhere else -30,
                random.uniform(-30, 30), random.uniform(90, 220), random.uniform(0, 360), random.uniform(-120, 120)]

    # ---------- input ----------
    def key(self, k):
        if k == pygame.K_ESCAPE:
            return False
        if k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.algo = ALGOS[k - pygame.K_1]
        elif k == pygame.K_a:
            self.start_ai()
        elif k == pygame.K_p:
            self.start_manual()
        elif k == pygame.K_r:
            self.reset()
        elif k == pygame.K_s:
            self.speed = (self.speed + 1) % len(SPEEDS)
        elif k == pygame.K_c:
            self.delay_i = (self.delay_i + 1) % len(DELAYS)
            self.new_island()
            self.reset()
        elif k == pygame.K_e:
            self.show_explored = not self.show_explored
        elif k == pygame.K_f:
            self.follow = not self.follow
        elif self.mode == "manual":
            action = {pygame.K_UP: "Up", pygame.K_DOWN: "Down", pygame.K_LEFT: "Left",
                      pygame.K_RIGHT: "Right", pygame.K_SPACE: "Wait"}.get(k)
            if action:
                nxt = dict(self.isl.successors(self.cur)).get(action)
                if nxt is None:
                    self.msg = "Blocked: wall, collapsed ground, river without Courage, or too late."
                else:
                    self.cur = nxt
                    self.msg = "Tick %d/%d" % (self.cur[3], self.isl.T)
                    self.after_move()
        return True

    def pan_keys(self, dt):
        if self.mode == "manual":
            return
        keys = pygame.key.get_pressed()
        dx = (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * 600 * dt / self.zoom
        dy = (keys[pygame.K_DOWN] - keys[pygame.K_UP]) * 600 * dt / self.zoom
        if dx or dy:
            self.follow = False
            self.cam[0] += dx
            self.cam[1] += dy

    # ---------- update ----------
    def update(self, dt):
        self.time += dt
        _, interval, rate = SPEEDS[self.speed]
        if self.mode == "ai":
            self.ai_t += dt
            if self.ai_t >= interval and self.ai_i < len(self.path):
                self.ai_t = 0.0
                self.cur = self.path[self.ai_i]
                self.ai_i += 1
                if self.ai_i >= len(self.path):
                    self.after_move()
        for cell in self.coll_cells:
            target = 1.0 if self.cur[3] >= self.isl.collapse[cell[0]][cell[1]] else 0.0
            v = self.fall[cell]
            self.fall[cell] = v + clamp(target - v, -dt * 2.2, dt * 2.2)
        r, c, emo, t = self.cur
        vr, vc = self.isl.villain_at(t)
        off = 0.45 if self.mode == "won" else 0.0
        f = 1 - math.exp(-min(dt, 0.1) * rate)
        tx, ty, ux, uy = c - off, r, vc + off, vr
        self.hmove = math.hypot(tx - self.hx, ty - self.hy) > 0.03
        self.vmove = math.hypot(ux - self.vx, uy - self.vy) > 0.03
        self.hx += (tx - self.hx) * f
        self.hy += (ty - self.hy) * f
        self.vx += (ux - self.vx) * f
        self.vy += (uy - self.vy) * f
        if self.mode == "catching":
            self.catch_t += dt
            if (math.hypot(self.hx - c, self.hy - r) < 0.2 and math.hypot(self.vx - c, self.vy - r) < 0.2) or self.catch_t > 2.5:
                self.win()
        if self.mode == "won":
            self.zoom += (2.0 - self.zoom) * (1 - math.exp(-dt * 2))
            for m in self.confetti:
                m[0] += m[2] * dt
                m[1] += m[3] * dt
                m[4] += m[5] * dt
            self.confetti = [m for m in self.confetti if m[1] < self.H + 40] + \
                            [self.new_melon() for _ in range(sum(1 for m in self.confetti if m[1] >= self.H + 40))]
        if self.follow:
            if self.mode == "won":
                gx, gy = (self.hx + self.vx) / 2, (self.hy + self.vy) / 2
            else:
                gx, gy = self.hx, self.hy
            k = 1 - math.exp(-dt * 5)
            self.cam[0] += ((gx + .5) * TS - self.cam[0]) * k
            self.cam[1] += ((gy + .5) * TS - self.cam[1]) * k

    # ---------- drawing ----------
    def to_screen(self, wx, wy):
        return (wx - self.cam[0]) * self.zoom + self.W / 2, (wy - self.cam[1]) * self.zoom + self.H / 2

    def draw(self):
        scr = self.screen
        scr.fill(SEA)
        z = round(self.zoom * 20) / 20
        if self.scaled_z != z:
            self.scaled = pygame.transform.smoothscale(self.base, (int(COLS * TS * z), int(ROWS * TS * z)))
            self.scaled_z = z
        ox, oy = self.to_screen(0, 0)
        scr.blit(self.scaled, (ox, oy))
        ts = TS * z
        for (r, c), v in self.fall.items():
            if v <= 0.01:
                continue
            rect = pygame.Rect(ox + c * ts, oy + r * ts, ts + 1, ts + 1)
            if v >= 0.99:
                pygame.draw.rect(scr, SEA, rect)
            else:
                shake = math.sin(self.time * 30 + c) * 2
                pygame.draw.rect(scr, (60, 40, 30), rect.move(shake, v * 6))
        if self.show_explored and self.explored:
            tile = pygame.Surface((max(1, int(ts * .8)), max(1, int(ts * .8))), pygame.SRCALPHA)
            tile.fill(ALGO_COLORS[self.algo] + (120,))
            for (r, c) in self.explored:
                scr.blit(tile, (ox + c * ts + ts * .1, oy + r * ts + ts * .1))
        self.draw_characters()
        for m in self.confetti:
            img = pygame.transform.rotate(self.melon, m[4])
            scr.blit(img, (m[0] - img.get_width() / 2, m[1] - img.get_height() / 2))
        self.draw_hud()
        if self.mode == "won":
            self.draw_victory()
        pygame.display.flip()

    def label(self, text, x, y, color):
        img = self.small.render(fix(text), True, color)
        bg = pygame.Surface((img.get_width() + 10, img.get_height() + 4), pygame.SRCALPHA)
        bg.fill((15, 23, 42, 190))
        self.screen.blit(bg, (x - bg.get_width() / 2, y))
        self.screen.blit(img, (x - img.get_width() / 2, y + 2))

    def draw_characters(self):
        won, z = self.mode == "won", self.zoom
        s = TS * z
        vx, vy = self.to_screen((self.vx + .5) * TS, (self.vy + .5) * TS)
        hx, hy = self.to_screen((self.hx + .5) * TS, (self.hy + .5) * TS)
        draw_villain(self.screen, vx, vy, s, self.time, self.vmove, won)
        draw_hero(self.screen, hx, hy, s, self.time, self.hmove, won)
        self.label(VILLAIN_NAME, vx, vy - s * 0.95, (252, 165, 165))
        emo = self.cur[2]
        self.label("%s - %s" % (HERO_NAME, EMO_NAMES[emo]), hx, hy - s * 0.95, EMO_COLORS[emo])

    def draw_hud(self):
        lines = [("ISLAND CHASE", self.font, (56, 189, 248)),
                 ("Algorithm: %s   (keys 1 BFS, 2 DFS, 3 Greedy, 4 A*)" % self.algo, self.small, (226, 232, 240)),
                 ("Speed: %s (S)    Collapse: %s (C)" % (SPEEDS[self.speed][0], DELAYS[self.delay_i][0]), self.small, (226, 232, 240)),
                 ("Tick %d / %d    Emotion: %s" % (self.cur[3], self.isl.T, EMO_NAMES[self.cur[2]]), self.small, EMO_COLORS[self.cur[2]]),
                 (self.msg, self.small, (253, 224, 71))]
        w, h = 430, 20 + len(lines) * 20 + 130
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        panel.fill((15, 23, 42, 205))
        y = 10
        for text, font, color in lines:
            panel.blit(font.render(text, True, color), (12, y))
            y += 20
        y += 6
        for i, head in enumerate(["Algo", "Caught", "Cost", "Nodes"]):
            panel.blit(self.small.render(head, True, (148, 163, 184)), (12 + i * 80, y))
        for res in self.table:
            y += 18
            col = ALGO_COLORS[res["name"]]
            vals = [res["name"], "yes" if res["found"] else "no", str(res["cost"]), str(res["expanded"])]
            for i, v in enumerate(vals):
                panel.blit(self.small.render(v, True, col if i == 0 else (226, 232, 240)), (12 + i * 80, y))
        y += 24
        panel.blit(self.small.render("A: AI   P: play (arrows, Space)   R: reset   E: explored", True, (148, 163, 184)), (12, y))
        panel.blit(self.small.render("Wheel: zoom   Drag / arrows: move map   F: follow hero", True, (148, 163, 184)), (12, y + 17))
        self.screen.blit(panel, (8, 8))

    def draw_victory(self):
        l1 = self.big.render(fix(VICTORY_LINE.format(hero=HERO_NAME, villain=VILLAIN_NAME)), True, (255, 255, 255))
        l2 = self.big.render(fix(VICTORY_MESSAGE), True, (253, 224, 71))
        w, h = max(l1.get_width(), l2.get_width()) + 50, l1.get_height() + l2.get_height() + 36
        x, y = self.W / 2 - w / 2, 18
        panel = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(panel, (15, 23, 42, 230), (0, 0, w, h), border_radius=14)
        self.screen.blit(panel, (x, y))
        self.screen.blit(l1, (self.W / 2 - l1.get_width() / 2, y + 12))
        self.screen.blit(l2, (self.W / 2 - l2.get_width() / 2, y + 20 + l1.get_height()))

    # ---------- main loop ----------
    def run(self):
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    running = self.key(e.key)
                elif e.type == pygame.VIDEORESIZE:
                    self.W, self.H = e.w, e.h
                elif e.type == pygame.MOUSEWHEEL:
                    self.zoom = clamp(self.zoom * (1.1 ** e.y), 0.4, 3.0)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button in (1, 2, 3):
                    self.dragging = True
                elif e.type == pygame.MOUSEBUTTONUP and e.button in (1, 2, 3):
                    self.dragging = False
                elif e.type == pygame.MOUSEMOTION and self.dragging:
                    self.follow = False
                    self.cam[0] -= e.rel[0] / self.zoom
                    self.cam[1] -= e.rel[1] / self.zoom
            self.pan_keys(dt)
            self.update(dt)
            self.draw()
        self.stop_sound()
        pygame.quit()


def run(delay=5):
    Game(delay).run()


# =============================================================================
# 4. MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Island Chase - search algorithms game")
    ap.add_argument("--compare", action="store_true", help="print algorithm comparison and exit")
    ap.add_argument("--delay", type=int, default=5, choices=[3, 5, 8])
    args = ap.parse_args()
    if args.compare:
        compare(args.delay)
        return
    if pygame is None:
        print("Pygame is not installed. Run:  pip install pygame")
        return
    run(args.delay)


if __name__ == "__main__":
    main()
