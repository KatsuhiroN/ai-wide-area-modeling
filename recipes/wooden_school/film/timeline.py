"""The film as a table.  72 beats a minute, 4/4: half a bar = 1.6667 s; every cut lies on a half bar, so the pictures and the music agree."""
FPS = 24; HB = 60 / 72 * 2; XF = 1.0
SEG = [  # name, half bars
    ("A_aerial", 6), ("B_front", 5), ("C_corridor", 5), ("D_staff", 4), ("E_class", 8), ("title", 4),
    ("G1_survey", 5), ("G_layers", 8), ("G3_compare", 7),
    ("H_corridor", 6), ("H_room", 6), ("H_cloth", 5),
    ("R1_gate", 6), ("R2_front", 4), ("R3_corridor", 4), ("R4_back", 6), ("R5_faces", 5), ("R6_hands", 5), ("R7_organ", 5), ("R8_class", 8),
    ("Z_aerial", 7), ("credits", 6)]
T, LEN = {}, {}; t = 0
for n, k in SEG: T[n] = t * HB; LEN[n] = k * HB; t += k
TOTAL = t * HB
CUT = {"title", "R1_gate", "credits"}                               # segments that begin out of black / white instead of a dissolve
FLASH = (T["E_class"] + 9.3, 2.5)                                             # the class appears for a moment
SECTION = [("G1_survey", "一", "測る", "Measuring"), ("H_corridor", "二", "時計を戻す", "Turning Back the Clock"), ("R1_gate", "三", "ある春の朝", "A Morning in Spring"), ("Z_aerial", "四", "いま", "Today")]
CAP = [  # segment, from, to (s in the segment), Japanese, English
    ("A_aerial", 3.0, 9.0, "山あいに、古い木造校舎が残っている。",
        "An old wooden schoolhouse still stands in the hills."),
    ("B_front", 1.6, 7.6, "いつからか、子どもの声は聞こえなくなった。",
        "At some point, the children’s voices fell silent."),
    ("C_corridor", 1.4, 7.7, "廊下の床は抜け、外の緑が、中まで入ってくる。",
        "The corridor floor has given way, and the green is creeping in."),
    ("D_staff", 1.0, 6.2, "机の上に、瓶が一本。積まれたままの椅子。",
        "A single bottle on the desk. Chairs, still stacked."),
    ("E_class", 2.4, 7.4, "黒板は、まだ正面にある。",
        "The blackboard is still there, at the front."),
    ("E_class", 9.2, 13.0, "ここに、どんな朝があったのだろう。",
        "What were the mornings here like?"),
    ("G1_survey", 1.2, 7.8, "360 度カメラの映像 10 分から、撮影位置を求める。",
        "From ten minutes of 360° footage, the camera positions are worked out."),
    ("G_layers", 1.0, 5.4, "約 4,500 万の点から、寸法を読む。",
        "Some 45 million points give the dimensions."),
    ("G_layers", 5.9, 9.2, "部材を、ひとつずつ作る。",
        "Each part is built, one by one."),
    ("G_layers", 9.7, 13.2, "色と傷みを、計算で描く。",
        "Colour and decay are drawn by calculation."),
    ("G3_compare", .6, 5.5, "同じ位置から描いて、写真と見くらべる。",
        "Rendered from the same spot, and held against the photo."),
    ("G3_compare", 6.1, 11.3, "ずれを見つけて、直す。その繰り返し。",
        "Find what is off, fix it, and look again."),
    ("H_corridor", 1.2, 5.2, "寸法も柱の位置も、いまのまま。",
        "Dimensions and posts stay just as they are today."),
    ("H_corridor", 5.5, 9.8, "傷んだところだけを、元の姿に戻す。",
        "Only what has decayed is returned to how it was."),
    ("H_room", 1.8, 5.9, "机を入れ、黒板に字を書く。",
        "Desks go in. Words go up on the blackboard."),
    ("H_room", 6.3, 9.8, "先生と、四十人の生徒。",
        "A teacher, and forty pupils."),
    ("H_cloth", .6, 4.6, "着物も学生服も、布の計算で着せた。",
        "Kimono and uniforms, fitted by cloth simulation."),
    ("H_cloth", 5.0, 8.3, "どの顔も、実在の人ではない。",
        "These are not the faces of real people."),
    ("R1_gate", 3.4, 9.0, "昭和のはじめ。四月。",
        "The early 1930s. April."),
    ("R2_front", 1.2, 5.8, "始業の鐘が鳴る。",
        "The bell rings for the first lesson."),
    ("R3_corridor", 1.0, 6.0, "廊下の先から、声が聞こえてくる。",
        "From down the corridor, voices."),
    ("R4_back", 1.8, 8.6, "サイタ　サイタ　サクラガ　サイタ",
        "“They’re out, they’re out, the cherry blossoms are out!”"),
    ("R5_faces", 1.4, 7.0, "四十の声が、そろう。",
        "Forty voices, as one."),
    ("R6_hands", 1.2, 6.8, "わかる人は、手をあげて。",
        "Hands up, if you know the answer."),
    ("R7_organ", 1.4, 7.2, "つぎは、唱歌の時間。",
        "Next comes the singing lesson."),
    ("R8_class", 7.4, 10.0, "声は、もう聞こえない。",
        "The voices are gone."),
    ("R8_class", 10.3, 13.3, "黒板は、いまもここにある。",
        "The blackboard is still here."),
    ("Z_aerial", 2.4, 6.7, "測ることは、思い出すことに似ている。",
        "Measuring is a little like remembering."),
    ("Z_aerial", 7.0, 11.4, "校舎は今日も、山あいに立っている。",
        "And still the school stands among the hills.")]
if __name__ == "__main__":
    for n, _ in SEG: print("%6.2f  %5.2f  %s" % (T[n], LEN[n], n))
    print("total %.1f s = %d:%04.1f, %d frames" % (TOTAL, TOTAL // 60, TOTAL % 60, round(TOTAL * FPS)))
    for s, a, b, x, e in CAP: n = len(x.replace("\n", "").replace("　", "")); assert b <= LEN[s] + .3, (s, b, LEN[s]); print("%4.1f letters/s  %s" % (n / (b - a - .6), x.replace("\n", " / "))) if n / (b - a - .6) > 5.2 else None
    for s, a, b, x, e in CAP: n = len(e) / (b - a - .6); print("%4.1f characters/s  %s" % (n, e)) if n > 15 else None          # English: at most about 17 a second
