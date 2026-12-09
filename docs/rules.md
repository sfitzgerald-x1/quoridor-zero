# How to play Quoridor

Two players, a board of nine squares by nine, one pawn each and ten walls each.

- **The goal.** Your pawn starts in the middle of your own edge. Be the first to reach any square of the opposite edge.
- **A turn.** Do one thing: step your pawn, or place a wall. Then it is the other player's turn.
- **A step.** One square up, down, left or right, onto an empty square. Never diagonally, never through a wall.
- **A wall.** It is two squares long, goes in the gaps between squares, and stays for the rest of the game. It may not overlap or cross another wall, and it may not leave either pawn with no way to its goal. Once your ten are placed you can only step.
- **The jump.** If the other pawn is on the square next to yours, with no wall between you, you may go past it instead of stepping: straight over it, or diagonally, onto the square at either side of it. Each is allowed wherever no wall or edge of the board is in its way. The diagonal is not kept for when the straight jump is blocked: both are open to you at once.
- **A draw.** The same position for the third time, or 200 turns played in all (100 each).

For implementers: the exact rules the engine follows are in [normal-duel-v1-rules.md](normal-duel-v1-rules.md).
