#!/usr/bin/env bash
# git push 를 묶는 훅(CLAUDE.md "세션 사이 소통"): Bash 명령에 git push 가 있을 때만 일한다.
#   pre  : push 전에 git pull(합침). 실패하면 push 를 막고 까닭을 돌려준다. 지금 origin 머리를 적어 둔다.
#   post : push 뒤 새로 올라간 커밋 목록과 함께 "상대 세션에 바로 알려라" 를 모델에게 넣는다.
# 입력은 훅 JSON(stdin). jq 없이 문자열로만 본다(Windows Git Bash 에 jq 가 없음).
mode="$1"
input="$(cat)"
printf '%s' "$input" | grep -Eq 'git[^"]*[[:space:]]push' || exit 0
printf '%s' "$input" | grep -Eq 'push[^"]*(--dry-run|-n[[:space:]])' && exit 0

dir="${CLAUDE_PROJECT_DIR:-$(pwd)}"
cd "$dir" 2>/dev/null || exit 0
git rev-parse --git-dir >/dev/null 2>&1 || exit 0
mark="$(git rev-parse --git-common-dir)/claude-prepush"
branch="$(git rev-parse --abbrev-ref HEAD)"

esc() { sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' | awk 'BEGIN{ORS="\\n"} {print}'; }

if [ "$mode" = pre ]; then
  git fetch -q origin 2>/dev/null
  git rev-parse "origin/$branch" > "$mark" 2>/dev/null
  out="$(git -c user.name=juyoung020 -c user.email=151780134+juyoung020@users.noreply.github.com pull --no-rebase --no-edit -q origin "$branch" 2>&1)"
  if [ $? -ne 0 ]; then
    why="$(printf 'push 전 git pull 실패 — 충돌을 풀고(CHANGELOG 는 둘 다 살림) 빌드·시험 뒤 다시 push 하라:\n%s' "$out" | esc)"
    printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"%s"}}\n' "$why"
  fi
  exit 0
fi

if [ "$mode" = post ]; then
  git fetch -q origin 2>/dev/null
  old="$(cat "$mark" 2>/dev/null)"
  rm -f "$mark"
  new="$(git rev-parse "origin/$branch" 2>/dev/null)"
  [ -n "$new" ] && [ "$old" != "$new" ] || exit 0
  list="$(git log --oneline --no-merges "${old:+$old..}$new" 2>/dev/null | head -20)"
  [ -n "$list" ] || list="$(git log --oneline -1 "$new")"
  msg="$(printf 'push 됨 (origin/%s → %s). CLAUDE.md "세션 사이 소통" 규칙: 지금 바로 SendMessage 로 이 저장소를 함께 쓰는 상대 세션(연구실 PC \"PAM 저장소 클론\" 또는 데스크톱 PAM 감독 세션, ListAgents 로 확인)에 커밋 번호와 바뀐 동작 한 줄씩 알려라. 이 세션의 에이전트들에게는 새 master 위로 rebase 하라고 알려라.\n새 커밋:\n%s' "$branch" "${new:0:7}" "$list" | esc)"
  printf '{"hookSpecificOutput":{"hookEventName":"PostToolUse","additionalContext":"%s"},"systemMessage":"push 됨 %s — 상대 세션에 알리기"}\n' "$msg" "${new:0:7}"
fi
exit 0
