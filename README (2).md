# Island Chase - Search Algorithms Project (CF321)

**Fundamentals of AI - Project 1 (Search Algorithms)**

A villain runs toward the island exit and destroys every cell he leaves behind (after a short delay).
The hero must catch him before he escapes. The AI uses a search algorithm to plan the hero's route.
Algorithms implemented: **BFS, DFS, Greedy Best-First Search and A\*** (A\* is the main one).

## Play online (no installation)
**Link: https://nourhanelfky63-ai.github.io/island-chase/**
The same game in the browser (3D island, free camera, zoom, your own victory audio/video).
It uses the same map, problem definition and algorithms as the Python version.

## Run the Python version
```bash
pip install pygame
python island_chase.py              # open the game window
python island_chase.py --compare    # print the algorithm comparison table (no window)
python island_chase.py --delay 3    # collapse delay: 8 late, 5 normal, 3 early
```
Requires Python 3.8+ and `pygame` (`pip install pygame`). The search part and `--compare` work even without pygame.

## Problem definition
| Item | Definition |
|------|------------|
| **State** | `(row, col, emotion, time)` where emotion is FEAR, CALM or COURAGE |
| **Initial state** | hero start cell, CALM, time 0 |
| **Goal** | hero and villain in the same cell at the same tick, before the villain reaches the exit |
| **Actions** | Up, Down, Left, Right, Wait |
| **Cost** | time ticks: Fear step = 2, Calm/Courage step = 1, river = 2 (Courage only) |
| **Forbidden** | walls, collapsed cells, rivers without Courage |

Zones change the hero's emotion: Fear zone (slow), Calm zone, Courage zone (can swim rivers).
The villain follows a fixed shortest path to the exit, so the problem is an *interception problem*
that classic search can solve (time is part of the state).

## Heuristic (A\* and Greedy)
`h(state)` = the earliest tick `t'` such that the villain's position at `t'` is within Manhattan
distance `t' - t` of the hero.
It is **admissible** because every action takes at least 1 tick, so no plan can catch the villain faster.

## Results (default map, collapse delay 5)
| Algorithm | Cost (ticks) | Moves | Nodes expanded | Optimal? |
|-----------|--------------|-------|----------------|----------|
| **A\***   | **19**       | 19    | **142**        | Yes |
| BFS       | 22           | 16    | 7962           | No (fewest moves, not least time) |
| Greedy    | 22           | 17    | 18             | No |
| DFS       | 30           | 30    | 18662          | No |

A\* is the only algorithm that guarantees the earliest catch, and it expands far fewer nodes than BFS.
Greedy is fast but can pick a worse route. DFS finds a solution but a long, wandering one.

## Controls
| Key | Action |
|-----|--------|
| `1` `2` `3` `4` | choose BFS / DFS / Greedy / A\* |
| `A` | the AI catches the villain with the chosen algorithm |
| `P` | play yourself (arrow keys move, `Space` waits) |
| `R` | reset |
| `S` | speed: slow / medium / fast |
| `C` | collapse delay: late / normal / early |
| `E` | show the cells the algorithm explored |
| `F` | follow the hero |
| Mouse wheel / drag / arrows | zoom and move the map |

## Customize
Edit the **CONFIG** block at the top of `island_chase.py`: hero and villain names, the victory line,
your own message, and `VICTORY_SOUND = "victory.mp3"` (put the file next to the script).

## Team
| Name | ID |
|------|----|
| Nourhan Mohamed | 24030041 |
| Roaa Mohamed | 24030170 |
| Haidy Mohamed | 24030061 |
