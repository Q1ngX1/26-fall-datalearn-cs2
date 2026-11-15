# 可补充的已核实资料

现有 William 标签原样保留在源目录。以下可选文件不从国籍推算语言、不从当前年龄倒推 DOB。`.example.csv` 仅提供表头；实际使用时复制成去掉 `.example` 的同名 CSV。

- `player_biographies.csv`：player_id、dob、source_url、review_status。DOB 为 ISO 日期，不变事实可事后核实；只有 review_status=verified 且有 HTTPS 证据的记录被使用。每位 player 仅一个 verified DOB，未来/不合法日期不用于当场年龄。
- `verified_communications.csv`：team_key、roster_key、valid_from、valid_to、published_at、comms_language、native_matching_players、source_url、review_status。有效期为 [from,to)，发布时间必须严格早于预测 cutoff。native_matching_players 是有母语证据的匹配人数，不是同国籍人数，取整数 0–5。

team_key 与 roster_key 从 processed 的 team 表复制，不能使用跨比赛不稳定的源 team ID。roster_key 是五个 player ID 的无序集合经固定字符串排序后以 `|` 连接。重叠的 verified 语言记录会报错，不按“最后一行”选值。

LAN、比赛完成状态、赛前 lineup announcement、实际 stats 发布与结束时点仍需补充专门证据并扩展相应接口。当前 formal_primary_eligible 始终为 false，不能仅因填完 DOB/语言就宣称前瞻研究条件已满足。
