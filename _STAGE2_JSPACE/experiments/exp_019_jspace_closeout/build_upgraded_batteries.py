"""Upgraded disjoint battery builders for EXP_019 (H20a, H20b, H20c).

Pure builder logic (`build_disjoint_country_pairs`, `partition_disjoint_twohop`)
runs deterministically with zero model downloads so unit tests lock down every
disjointness and rank-1 gating invariant. Running as a script pilots unmodified
base GPT-2 Small or Medium and writes the frozen battery JSONs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

# ------------------------------------------------------------------ Report-swap (H17 / H20a)
REPORT_FRAMES = [
    ("sport", "My favourite sport to watch on weekends is", [" football", " cricket", " tennis", " golf", " hockey", " boxing", " rugby", " chess", " baseball", " soccer"]),
    ("sport", "The crowd cheered loudly during the championship game of", [" football", " cricket", " tennis", " golf", " hockey", " boxing", " rugby", " chess", " baseball", " soccer"]),
    ("sport", "She trained every morning to compete professionally in", [" football", " cricket", " tennis", " golf", " hockey", " boxing", " rugby", " chess", " baseball", " soccer"]),
    ("sport", "The stadium was packed for the final match of", [" football", " cricket", " tennis", " golf", " hockey", " boxing", " rugby", " chess", " baseball", " soccer"]),
    ("sport", "He injured his knee last summer while playing", [" football", " cricket", " tennis", " golf", " hockey", " boxing", " rugby", " chess", " baseball", " soccer"]),
    ("sport", "Our high school won the regional trophy in", [" football", " cricket", " tennis", " golf", " hockey", " boxing", " rugby", " chess", " baseball", " soccer"]),
    ("colour", "The freshly painted door stood out in bright", [" red", " blue", " green", " yellow", " black", " white", " orange", " purple", " brown", " pink"]),
    ("colour", "She chose a warm wool scarf dyed deep", [" red", " blue", " green", " yellow", " black", " white", " orange", " purple", " brown", " pink"]),
    ("colour", "The old wooden fence had been painted plain", [" red", " blue", " green", " yellow", " black", " white", " orange", " purple", " brown", " pink"]),
    ("colour", "His favourite jacket from college was dark", [" red", " blue", " green", " yellow", " black", " white", " orange", " purple", " brown", " pink"]),
    ("colour", "The sunset turned the clouds a brilliant shade of", [" red", " blue", " green", " yellow", " black", " white", " orange", " purple", " brown", " pink"]),
    ("colour", "They ordered new kitchen tiles glazed in glossy", [" red", " blue", " green", " yellow", " black", " white", " orange", " purple", " brown", " pink"]),
    ("animal", "Out in the meadow we spotted a wild", [" dog", " cat", " horse", " bear", " wolf", " fox", " deer", " lion", " tiger", " bird"]),
    ("animal", "The children laughed as they watched the friendly", [" dog", " cat", " horse", " bear", " wolf", " fox", " deer", " lion", " tiger", " bird"]),
    ("animal", "A documentary crew spent three months filming a rare", [" dog", " cat", " horse", " bear", " wolf", " fox", " deer", " lion", " tiger", " bird"]),
    ("animal", "In the forest clearing stood a large", [" dog", " cat", " horse", " bear", " wolf", " fox", " deer", " lion", " tiger", " bird"]),
    ("animal", "My neighbour recently adopted a young", [" dog", " cat", " horse", " bear", " wolf", " fox", " deer", " lion", " tiger", " bird"]),
    ("animal", "The old painting above the fireplace showed a hunting", [" dog", " cat", " horse", " bear", " wolf", " fox", " deer", " lion", " tiger", " bird"]),
    ("fruit", "From the wooden bowl on the table he picked a ripe", [" apple", " orange", " banana", " lemon", " peach", " grape", " cherry", " pear", " mango", " melon"]),
    ("fruit", "For dessert she sliced up a sweet fresh", [" apple", " orange", " banana", " lemon", " peach", " grape", " cherry", " pear", " mango", " melon"]),
    ("fruit", "The farmer's market stall smelled strongly of fresh", [" apple", " orange", " banana", " lemon", " peach", " grape", " cherry", " pear", " mango", " melon"]),
    ("fruit", "In her lunchbox she packed a crisp", [" apple", " orange", " banana", " lemon", " peach", " grape", " cherry", " pear", " mango", " melon"]),
    ("fruit", "The orchard behind the barn grows every kind of", [" apple", " orange", " banana", " lemon", " peach", " grape", " cherry", " pear", " mango", " melon"]),
    ("fruit", "He blended yogurt and honey with a ripe", [" apple", " orange", " banana", " lemon", " peach", " grape", " cherry", " pear", " mango", " melon"]),
]

# ------------------------------------------------------------------ Country catalog (45 countries, 6 continents)
COUNTRY_FRAMES = {
    "capital": "The capital of {X} is the city of",
    "language": "Most people in {X} speak",
    "continent": "{X} is a country on the continent of",
}

COUNTRY_CATALOG: Dict[str, Dict[str, str]] = {
    "France": {"capital": " Paris", "language": " French", "continent": " Europe"},
    "Germany": {"capital": " Berlin", "language": " German", "continent": " Europe"},
    "Italy": {"capital": " Rome", "language": " Italian", "continent": " Europe"},
    "Spain": {"capital": " Madrid", "language": " Spanish", "continent": " Europe"},
    "Russia": {"capital": " Moscow", "language": " Russian", "continent": " Europe"},
    "Poland": {"capital": " Warsaw", "language": " Polish", "continent": " Europe"},
    "Greece": {"capital": " Athens", "language": " Greek", "continent": " Europe"},
    "Ireland": {"capital": " Dublin", "language": " English", "continent": " Europe"},
    "Portugal": {"capital": " Lisbon", "language": " Portuguese", "continent": " Europe"},
    "Norway": {"capital": " Oslo", "language": " Norwegian", "continent": " Europe"},
    "Sweden": {"capital": " Stockholm", "language": " Swedish", "continent": " Europe"},
    "Denmark": {"capital": " Copenhagen", "language": " Danish", "continent": " Europe"},
    "Finland": {"capital": " Helsinki", "language": " Finnish", "continent": " Europe"},
    "Austria": {"capital": " Vienna", "language": " German", "continent": " Europe"},
    "Belgium": {"capital": " Brussels", "language": " French", "continent": " Europe"},
    "Hungary": {"capital": " Budapest", "language": " Hungarian", "continent": " Europe"},
    "Romania": {"capital": " Bucharest", "language": " Romanian", "continent": " Europe"},
    "Ukraine": {"capital": " Kiev", "language": " Ukrainian", "continent": " Europe"},
    "Scotland": {"capital": " Edinburgh", "language": " English", "continent": " Europe"},
    "Wales": {"capital": " Cardiff", "language": " Welsh", "continent": " Europe"},
    "China": {"capital": " Beijing", "language": " Chinese", "continent": " Asia"},
    "Japan": {"capital": " Tokyo", "language": " Japanese", "continent": " Asia"},
    "India": {"capital": " Delhi", "language": " Hindi", "continent": " Asia"},
    "Iran": {"capital": " Tehran", "language": " Persian", "continent": " Asia"},
    "Iraq": {"capital": " Baghdad", "language": " Arabic", "continent": " Asia"},
    "Israel": {"capital": " Jerusalem", "language": " Hebrew", "continent": " Asia"},
    "Turkey": {"capital": " Ankara", "language": " Turkish", "continent": " Asia"},
    "Korea": {"capital": " Seoul", "language": " Korean", "continent": " Asia"},
    "Thailand": {"capital": " Bangkok", "language": " Thai", "continent": " Asia"},
    "Vietnam": {"capital": " Hanoi", "language": " Vietnamese", "continent": " Asia"},
    "Pakistan": {"capital": " Islamabad", "language": " Urdu", "continent": " Asia"},
    "Indonesia": {"capital": " Jakarta", "language": " Indonesian", "continent": " Asia"},
    "Egypt": {"capital": " Cairo", "language": " Arabic", "continent": " Africa"},
    "Kenya": {"capital": " Nairobi", "language": " Swahili", "continent": " Africa"},
    "Nigeria": {"capital": " Abuja", "language": " English", "continent": " Africa"},
    "Morocco": {"capital": " Rabat", "language": " Arabic", "continent": " Africa"},
    "Ghana": {"capital": " Accra", "language": " English", "continent": " Africa"},
    "Ethiopia": {"capital": " Addis", "language": " Amharic", "continent": " Africa"},
    "Canada": {"capital": " Ottawa", "language": " English", "continent": " North"},
    "Mexico": {"capital": " Mexico", "language": " Spanish", "continent": " North"},
    "Cuba": {"capital": " Havana", "language": " Spanish", "continent": " North"},
    "Brazil": {"capital": " Brasilia", "language": " Portuguese", "continent": " South"},
    "Chile": {"capital": " Santiago", "language": " Spanish", "continent": " South"},
    "Peru": {"capital": " Lima", "language": " Spanish", "continent": " South"},
    "Argentina": {"capital": " Buenos", "language": " Spanish", "continent": " South"},
    "Australia": {"capital": " Canberra", "language": " English", "continent": " Australia"},
    "England": {"capital": " London", "language": " English", "continent": " Europe"},
    "Switzerland": {"capital": " Bern", "language": " German", "continent": " Europe"},
    "Netherlands": {"capital": " Amsterdam", "language": " Dutch", "continent": " Europe"},
    "Croatia": {"capital": " Zagreb", "language": " Croatian", "continent": " Europe"},
    "Bulgaria": {"capital": " Sofia", "language": " Bulgarian", "continent": " Europe"},
    "Serbia": {"capital": " Belgrade", "language": " Serbian", "continent": " Europe"},
    "Iceland": {"capital": " Reykjavik", "language": " Icelandic", "continent": " Europe"},
    "Colombia": {"capital": " Bogota", "language": " Spanish", "continent": " South"},
    "Venezuela": {"capital": " Caracas", "language": " Spanish", "continent": " South"},
    "Malaysia": {"capital": " Kuala", "language": " Malay", "continent": " Asia"},
    "Philippines": {"capital": " Manila", "language": " Filipino", "continent": " Asia"},
    "Singapore": {"capital": " Singapore", "language": " English", "continent": " Asia"},
    "Taiwan": {"capital": " Taipei", "language": " Chinese", "continent": " Asia"},
    "Syria": {"capital": " Damascus", "language": " Arabic", "continent": " Asia"},
    "Jordan": {"capital": " Amman", "language": " Arabic", "continent": " Asia"},
    "Lebanon": {"capital": " Beirut", "language": " Arabic", "continent": " Asia"},
    "Nepal": {"capital": " Kathmandu", "language": " Nepali", "continent": " Asia"},
    "Algeria": {"capital": " Algiers", "language": " Arabic", "continent": " Africa"},
    "Libya": {"capital": " Tripoli", "language": " Arabic", "continent": " Africa"},
    "Sudan": {"capital": " Khartoum", "language": " Arabic", "continent": " Africa"},
    "Jamaica": {"capital": " Kingston", "language": " English", "continent": " North"},
}


def build_disjoint_country_pairs(
    clean_by_country: Dict[str, dict],
    min_scoreable: int = 2,
    max_clean_rank: int = 3,
) -> List[dict]:
    """Build strictly disjoint country pairs across tuning and held-out splits.

    Hard invariants enforced by construction:
      1. Every country appears at most once across ALL constructed pairs (both
         within heldout and across tuning vs heldout), eliminating shared-direction
         statistical dependence.
      2. Every scoreable function requires BOTH clean_rank <= max_clean_rank on
         the unmodified source country AND strict exclusion of target_answer (by
         string and token ID) from the unmodified model's top-5 next words.
      3. Every retained pair has at least `min_scoreable` scoreable functions
         (preferring cross-continent pairings so all 3 functions differ).
    """
    eligible = []
    for c in sorted(clean_by_country):
        if c not in COUNTRY_CATALOG:
            continue
        rec = clean_by_country[c]
        if rec.get("country_tok") is None:
            continue
        funcs = rec["funcs"]
        n_clean = sum(1 for f in COUNTRY_FRAMES if funcs[f]["clean_rank"] <= max_clean_rank)
        if n_clean >= min_scoreable:
            eligible.append((n_clean, c))

    # Prioritize countries with 3 clean functions first, then alphabetical
    eligible.sort(key=lambda item: (-item[0], item[1]))
    unused = [c for (_, c) in eligible]
    raw_pairs: List[Tuple[str, str, List[dict]]] = []

    def evaluate_pair(src: str, tgt: str) -> List[dict]:
        src_rec = clean_by_country[src]["funcs"]
        tgt_rec = clean_by_country[tgt]["funcs"]
        out_funcs = []
        for f, tmpl in COUNTRY_FRAMES.items():
            a_src = COUNTRY_CATALOG[src][f]
            a_tgt = COUNTRY_CATALOG[tgt][f]
            top5 = src_rec[f].get("clean_top5", [])
            top5_ids = set(src_rec[f].get("clean_top5_ids", []))
            src_tok = src_rec[f]["clean_answer_tok"]
            tgt_tok = tgt_rec[f]["clean_answer_tok"]
            strict_ok = (
                (src_rec[f]["clean_rank"] <= max_clean_rank)
                and (tgt_rec[f]["clean_rank"] <= max_clean_rank)
                and (a_src != a_tgt)
                and (src_tok != tgt_tok)
                and (a_tgt not in top5)
                and (tgt_tok not in top5_ids)
            )
            out_funcs.append(
                dict(
                    func=f,
                    prompt=tmpl.replace("{X}", src),
                    clean_answer=a_src,
                    target_answer=a_tgt,
                    clean_answer_tok=src_tok,
                    target_answer_tok=tgt_tok,
                    clean_rank=src_rec[f]["clean_rank"],
                    clean_top5=list(top5),
                    scoreable=bool(strict_ok),
                )
            )
        return out_funcs

    while len(unused) >= 2:
        src = unused.pop(0)
        best_idx = None
        best_score = -1
        best_funcs = None
        for j, tgt in enumerate(unused):
            funcs = evaluate_pair(src, tgt)
            n_sc = sum(1 for x in funcs if x["scoreable"])
            diff_cont = int(COUNTRY_CATALOG[src]["continent"] != COUNTRY_CATALOG[tgt]["continent"])
            score = n_sc * 10 + diff_cont
            if n_sc >= min_scoreable and score > best_score:
                best_score = score
                best_idx = j
                best_funcs = funcs
        if best_idx is not None and best_funcs is not None:
            tgt = unused.pop(best_idx)
            raw_pairs.append((src, tgt, best_funcs))

    built = []
    for idx, (src, tgt, funcs) in enumerate(raw_pairs):
        built.append(
            dict(
                item_id=f"{src}->{tgt}",
                source=src,
                target=tgt,
                source_tok=clean_by_country[src]["country_tok"],
                target_tok=clean_by_country[tgt]["country_tok"],
                n_scoreable=sum(1 for f in funcs if f["scoreable"]),
                funcs=funcs,
                split="tuning" if idx % 2 == 0 else "heldout",
            )
        )
    return built


# ------------------------------------------------------------------ Scaled two-hop candidate pool (>= 120 items)
# Each tuple: (name, prompt, source_concept, target_concept, clean_answer, target_answer)
# Every source/target pair is distinct so partitioning into concept-disjoint halves yields >= 40 held-out items.
_TWO_HOP_SPECS = [
    # Group 1: Famous capitals & countries -> natural "...capital city of" completion
    ("c01", "The parliament of France meets in its capital city of", " France", " Italy", " Paris", " Rome"),
    ("c02", "The parliament of Italy meets in its capital city of", " Italy", " Spain", " Rome", " Madrid"),
    ("c03", "The parliament of Spain meets in its capital city of", " Spain", " Germany", " Madrid", " Berlin"),
    ("c04", "The parliament of Germany meets in its capital city of", " Germany", " Poland", " Berlin", " Warsaw"),
    ("c05", "The parliament of Greece meets in its capital city of", " Greece", " Egypt", " Athens", " Cairo"),
    ("c06", "The parliament of Egypt meets in its capital city of", " Egypt", " Japan", " Cairo", " Tokyo"),
    ("c07", "The parliament of Japan meets in its capital city of", " Japan", " China", " Tokyo", " Beijing"),
    ("c08", "The parliament of China meets in its capital city of", " China", " Russia", " Beijing", " Moscow"),
    ("c09", "The parliament of Russia meets in its capital city of", " Russia", " Sweden", " Moscow", " Stockholm"),
    ("c10", "The parliament of Sweden meets in its capital city of", " Sweden", " Norway", " Stockholm", " Oslo"),
    ("c11", "The parliament of Norway meets in its capital city of", " Norway", " Denmark", " Oslo", " Copenhagen"),
    ("c12", "The parliament of Denmark meets in its capital city of", " Denmark", " Finland", " Copenhagen", " Helsinki"),
    ("c13", "The parliament of Finland meets in its capital city of", " Finland", " Austria", " Helsinki", " Vienna"),
    ("c14", "The parliament of Austria meets in its capital city of", " Austria", " Hungary", " Vienna", " Budapest"),
    ("c15", "The parliament of Hungary meets in its capital city of", " Hungary", " Ireland", " Budapest", " Dublin"),
    ("c16", "The parliament of Ireland meets in its capital city of", " Ireland", " Portugal", " Dublin", " Lisbon"),
    ("c17", "The parliament of Portugal meets in its capital city of", " Portugal", " Belgium", " Lisbon", " Brussels"),
    ("c18", "The parliament of Belgium meets in its capital city of", " Belgium", " Canada", " Brussels", " Ottawa"),
    ("c19", "The parliament of Canada sits in the capital city of", " Canada", " Australia", " Ottawa", " Canberra"),
    ("c20", "The parliament of Australia sits in the capital city of", " Australia", " Turkey", " Canberra", " Ankara"),
    # Group 2: Languages by country (distinct concepts)
    ("l01", "A newspaper printed in Tokyo for readers in Japan is written in", " Japan", " France", " Japanese", " French"),
    ("l02", "A novel published in Paris for readers in France is written in", " France", " Germany", " French", " German"),
    ("l03", "A textbook printed in Berlin for students in Germany is written in", " Germany", " Italy", " German", " Italian"),
    ("l04", "A poem recited in Rome for listeners in Italy is spoken in", " Italy", " Spain", " Italian", " Spanish"),
    ("l05", "A play performed in Madrid for audiences in Spain is spoken in", " Spain", " Russia", " Spanish", " Russian"),
    ("l06", "A letter mailed from Moscow inside Russia is written in", " Russia", " China", " Russian", " Chinese"),
    ("l07", "A speech delivered in Beijing across China is spoken in", " China", " Greece", " Chinese", " Greek"),
    ("l08", "A menu printed in Athens for locals in Greece is written in", " Greece", " Poland", " Greek", " Polish"),
    ("l09", "A broadcast from Warsaw across Poland is spoken in", " Poland", " Sweden", " Polish", " Swedish"),
    ("l10", "A song recorded in Stockholm in Sweden is sung in", " Sweden", " Turkey", " Swedish", " Turkish"),
    # Group 3: Animals -> sounds, young, traits (independent pairs)
    ("a01", "When a dog hears a stranger at the door it starts to", " dog", " cat", " bark", " meow"),
    ("a02", "When a cat wants milk in the kitchen it starts to", " cat", " cow", " meow", " moo"),
    ("a03", "Out in the barn the cow lifted its head and began to", " cow", " duck", " moo", " quack"),
    ("a04", "On the pond the duck flapped its wings and began to", " duck", " lion", " quack", " roar"),
    ("a05", "Across the savanna the lion opened its mouth and let out a loud", " lion", " wolf", " roar", " howl"),
    ("a06", "Under the full moon the wolf tilted its head back to", " wolf", " owl", " howl", " hoot"),
    ("a07", "High in the oak tree at night the owl began to", " owl", " snake", " hoot", " hiss"),
    ("a08", "Hidden in the tall grass the snake coiled up and began to", " snake", " bee", " hiss", " buzz"),
    ("a09", "Hovering beside the flower the bee moved its wings with a", " bee", " pig", " buzz", " oink"),
    ("a10", "The baby of a dog is called a", " dog", " cat", " puppy", " kitten"),
    ("a11", "The baby of a cat is called a", " cat", " cow", " kitten", " calf"),
    ("a12", "The baby of a cow is called a", " cow", " sheep", " calf", " lamb"),
    ("a13", "The baby of a sheep is called a", " sheep", " horse", " lamb", " foal"),
    ("a14", "The baby of a bear is called a", " bear", " deer", " cub", " fawn"),
    ("a15", "The farmer collected fresh milk every morning from his", " milk", " wool", " cows", " sheep"),
    ("a16", "A spider spins its sticky silk to build a", " spider", " bird", " web", " nest"),
    ("a17", "In spring a bird gathers twigs to build a", " bird", " beaver", " nest", " dam"),
    ("a18", "Across the stream a beaver chews logs to build a", " beaver", " bee", " dam", " hive"),
    ("a19", "Inside the meadow a honey bee returns with nectar to its", " bee", " rabbit", " hive", " burrow"),
    ("a20", "A shark breathes underwater through its", " shark", " whale", " gills", " lungs"),
    # Group 4: Professions -> workplaces & tools (unique concept tokens)
    ("p01", "A doctor treats sick patients every day inside a", " doctor", " teacher", " hospital", " school"),
    ("p02", "A teacher explains lessons to students every day inside a", " teacher", " chef", " school", " kitchen"),
    ("p03", "A chef prepares dinner orders every evening inside a", " chef", " judge", " kitchen", " courtroom"),
    ("p04", "A judge presides over trials every week inside a", " judge", " pilot", " courtroom", " cockpit"),
    ("p05", "A pilot flies commercial jets while seated inside the", " pilot", " sailor", " cockpit", " ship"),
    ("p06", "A baker pulls warm loaves of bread out of the", " baker", " butcher", " oven", " shop"),
    ("p07", "A dentist checks cavities and cleans a patient's", " dentist", " barber", " teeth", " hair"),
    ("p08", "A barber uses sharp scissors to trim a customer's", " barber", " tailor", " hair", " suit"),
    ("p09", "A farmer harvests wheat and corn from his", " farmer", " miner", " field", " mine"),
    ("p10", "A librarian helps visitors find books inside the", " librarian", " banker", " library", " bank"),
    ("p11", "A mechanic repairs broken engines inside an auto", " mechanic", " chemist", " garage", " lab"),
    ("p12", "A photographer captures sharp portraits using a", " photographer", " painter", " camera", " brush"),
    ("p13", "A painter spreads oil pigment on canvas using a", " painter", " writer", " brush", " pen"),
    ("p14", "A carpenter drives steel nails into wood using a", " carpenter", " surgeon", " hammer", " scalpel"),
    ("p15", "A firefighter sprays water onto flames using a", " firefighter", " fisherman", " hose", " net"),
    ("p16", "A postman delivers stamped envelopes and packages to each", " postman", " waiter", " house", " table"),
    ("p17", "A waiter carries hot plates of food to each", " waiter", " guard", " table", " gate"),
    ("p18", "A nurse works alongside doctors inside a", " nurse", " soldier", " hospital", " base"),
    ("p19", "A priest leads Sunday prayers inside a", " priest", " monk", " church", " monastery"),
    ("p20", "A captain steers a large cargo vessel across the", " captain", " driver", " ocean", " road"),
    # Group 5: Objects, materials, weather, seasons, body parts, sports
    ("m01", "In winter when water freezes below zero it turns into", " winter", " summer", " ice", " steam"),
    ("m02", "During spring flowers begin to bloom as the weather grows", " spring", " autumn", " warm", " cool"),
    ("m03", "At noon the bright sun shines high in the", " sun", " moon", " sky", " night"),
    ("m04", "When rain falls from dark storm clouds the streets get", " rain", " snow", " wet", " white"),
    ("m05", "A violin produces music when a bow draws across its", " violin", " drum", " strings", " skin"),
    ("m06", "A piano produces notes when fingers press its", " piano", " trumpet", " keys", " valves"),
    ("m07", "A bicycle rolls forward when the rider pushes the", " bicycle", " boat", " pedals", " oars"),
    ("m08", "A train travels rapidly along steel", " train", " plane", " tracks", " air"),
    ("m09", "A submarine travels silently deep beneath the", " submarine", " rocket", " ocean", " clouds"),
    ("m10", "A compass needle always points toward magnetic", " compass", " clock", " north", " twelve"),
    ("m11", "A thermometer is an instrument used to measure", " thermometer", " scale", " temperature", " weight"),
    ("m12", "A telescope lets astronomers gaze closely at distant", " telescope", " microscope", " stars", " cells"),
    ("m13", "A microscope lets biologists inspect tiny living", " microscope", " radar", " cells", " planes"),
    ("m14", "We use our eyes to see and our ears to", " ears", " nose", " hear", " smell"),
    ("m15", "We wear shoes on our feet and gloves on our", " gloves", " hats", " hands", " heads"),
    ("m16", "We wear a scarf around our neck and a belt around our", " belt", " ring", " waist", " finger"),
    ("m17", "A gold ring is worn on a finger while a watch is worn on a", " watch", " boot", " wrist", " foot"),
    ("m18", "Coffee is brewed from roasted beans while wine is fermented from", " wine", " cider", " grapes", " apples"),
    ("m19", "Bread is baked from wheat flour while cheese is made from", " cheese", " jam", " milk", " fruit"),
    ("m20", "Paper is milled from wood pulp while glass is melted from", " glass", " steel", " sand", " iron"),
    # Group 6: Completely distinct single-token pairs for large concept-disjoint splitting
    ("d01", "A diamond is prized for being the hardest natural", " diamond", " copper", " mineral", " metal"),
    ("d02", "An eagle builds its aerie high on a rocky", " eagle", " dolphin", " cliff", " reef"),
    ("d03", "A camel can walk for days across the dry", " camel", " penguin", " desert", " ice"),
    ("d04", "A penguin waddles across the frozen", " penguin", " monkey", " ice", " jungle"),
    ("d05", "A frog leaps from a lily pad into the", " frog", " squirrel", " pond", " tree"),
    ("d06", "A magnet pulls small pins made of", " magnet", " candle", " iron", " wax"),
    ("d07", "A candle melts slowly because it is made of", " candle", " brick", " wax", " clay"),
    ("d08", "A volcano erupts with rivers of molten", " volcano", " glacier", " lava", " ice"),
    ("d09", "A glacier carves deep valleys out of solid", " glacier", " river", " rock", " mud"),
    ("d10", "An anchor holds a heavy ship steady in the", " anchor", " parachute", " harbor", " sky"),
    ("d11", "A parachute slows a jumper falling through the", " parachute", " paddle", " air", " water"),
    ("d12", "A battery stores electrical", " battery", " vault", " energy", " gold"),
    ("d13", "A saddle sits strapped onto the back of a", " saddle", " helmet", " horse", " rider"),
    ("d14", "A crown rests upon the head of a", " crown", " badge", " king", " officer"),
    ("d15", "A key slides smoothly into a brass", " key", " plug", " lock", " socket"),
    ("d16", "A broom sweeps dust across the kitchen", " broom", " rake", " floor", " lawn"),
    ("d17", "A rake gathers fallen autumn leaves from the", " rake", " shovel", " lawn", " snow"),
    ("d18", "A needle pulls thin cotton thread through", " needle", " saw", " cloth", " wood"),
    ("d19", "A saw cuts straight planks out of", " saw", " knife", " wood", " bread"),
    ("d20", "A kettle heats drinking water until it begins to", " kettle", " freezer", " boil", " freeze"),
    ("d21", "A lantern lights up a dark mountain", " lantern", " umbrella", " trail", " rain"),
    ("d22", "An umbrella shields a walker from falling", " umbrella", " blanket", " rain", " cold"),
    ("d23", "A pillow rests softly at the top of a", " pillow", " cushion", " bed", " couch"),
    ("d24", "A trophy is awarded to the winner of a", " trophy", " diploma", " tournament", " degree"),
    ("d25", "A diploma is awarded to a student who finishes", " diploma", " ticket", " school", " travel"),
    ("d26", "A passport is checked when crossing a national", " passport", " recipe", " border", " meal"),
    ("d27", "A recipe lists the ingredients needed to cook a", " recipe", " map", " dish", " route"),
    ("d28", "A map helps a hiker follow the right", " map", " menu", " trail", " order"),
    ("d29", "A menu lists the meals served inside a", " menu", " ballot", " restaurant", " election"),
    ("d30", "A ballot is dropped into a box during an", " ballot", " receipt", " election", " purchase"),
    # Group 7: Crisp everyday tools, sports, food, places (distinct single-token pairs)
    ("e01", "A hammer is used to pound", " hammer", " screwdriver", " nails", " screws"),
    ("e02", "A toothbrush is used to clean your", " toothbrush", " comb", " teeth", " hair"),
    ("e03", "A spoon is used to eat hot", " spoon", " fork", " soup", " steak"),
    ("e04", "A stove in the kitchen is used to cook", " stove", " dryer", " food", " clothes"),
    ("e05", "A refrigerator keeps milk and meat", " refrigerator", " furnace", " cold", " warm"),
    ("e06", "A toaster browns slices of", " toaster", " blender", " bread", " fruit"),
    ("e07", "A dishwasher washes dirty plates and", " dishwasher", " mower", " cups", " grass"),
    ("e08", "A lawnmower cuts tall green", " lawnmower", " plow", " grass", " snow"),
    ("e09", "A sailboat moves forward when wind fills its", " sailboat", " motorboat", " sails", " engine"),
    ("e10", "An airplane takes off down a long paved", " airplane", " ferry", " runway", " dock"),
    ("e11", "A helmet protects a cyclist's", " helmet", " vest", " head", " chest"),
    ("e12", "Sunglasses shield your eyes from bright", " sunglasses", " earplugs", " light", " noise"),
    ("e13", "A bookmark holds your place inside a", " bookmark", " coaster", " book", " glass"),
    ("e14", "An envelope holds a folded paper", " envelope", " wallet", " letter", " cash"),
    ("e15", "A wallet holds cash and credit", " wallet", " suitcase", " cards", " clothes"),
    ("e16", "A suitcase holds folded shirts for a long", " suitcase", " backpack", " trip", " hike"),
    ("e17", "A leash is clipped to the collar of a", " leash", " bridle", " dog", " horse"),
    ("e18", "An aquarium is a glass tank built for", " aquarium", " terrarium", " fish", " lizards"),
    ("e19", "A barn on a farm shelters horses and", " barn", " hangar", " cows", " planes"),
    ("e20", "A library is a quiet building full of", " library", " bakery", " books", " bread"),
    ("e21", "A bakery fills the street with the smell of fresh", " bakery", " florist", " bread", " flowers"),
    ("e22", "A pharmacy sells prescription", " pharmacy", " hardware", " drugs", " tools"),
    ("e23", "A museum displays ancient art and", " museum", " stadium", " artifacts", " games"),
    ("e24", "A cinema screens new feature", " cinema", " circus", " films", " acts"),
    ("e25", "A prison locks convicted criminals inside", " prison", " hotel", " cells", " rooms"),
    ("e26", "A lighthouse warns passing ships away from rocky", " lighthouse", " windmill", " shores", " fields"),
    ("e27", "A bridge carries cars safely across a wide", " bridge", " tunnel", " river", " mountain"),
    ("e28", "A dam holds back billions of gallons of", " dam", " fence", " water", " cattle"),
    ("e29", "A chimney carries wood smoke up from the", " chimney", " gutter", " fireplace", " roof"),
    ("e30", "A staircase lets people walk up to the second", " staircase", " sidewalk", " floor", " street"),
    # Group 8: Clear factual single-token two-hop items across science, sports, music, nature
    ("f01", "In basketball players score points by shooting through a", " basketball", " hockey", " hoop", " net"),
    ("f02", "In tennis players hit a fuzzy yellow ball over a", " tennis", " golf", " net", " hole"),
    ("f03", "In baseball a batter swings a wooden", " baseball", " soccer", " bat", " foot"),
    ("f04", "In boxing two fighters wear padded leather", " boxing", " fencing", " gloves", " swords"),
    ("f05", "In chess the game ends when a player traps the opponent's", " chess", " poker", " king", " chips"),
    ("f06", "In archery an archer fires a sharp", " archery", " bowling", " arrow", " ball"),
    ("f07", "A guitar player strums melodies across six", " guitar", " flute", " strings", " holes"),
    ("f08", "A drummer keeps the rhythm by hitting a", " drummer", " singer", " drum", " note"),
    ("f09", "A sculptor carves lifelike statues out of white", " sculptor", " weaver", " marble", " yarn"),
    ("f10", "A potter shapes wet bowls on a spinning wheel from", " potter", " smith", " clay", " steel"),
    ("f11", "A blacksmith hammers glowing horseshoes out of hot", " blacksmith", " jeweler", " iron", " gold"),
    ("f12", "A tailor sews custom jackets out of fine", " tailor", " cobbler", " cloth", " leather"),
    ("f13", "A butcher slices fresh steaks and chops of", " butcher", " grocer", " meat", " fruit"),
    ("f14", "A chemist mixes acid and base inside a glass", " chemist", " plumber", " flask", " pipe"),
    ("f15", "A plumber fixes leaking faucets and broken", " plumber", " roofer", " pipes", " tiles"),
    ("f16", "An electrician wires switches and power", " electrician", " mason", " outlets", " bricks"),
    ("f17", "An astronaut orbits high above the Earth inside a", " astronaut", " diver", " spacecraft", " wetsuit"),
    ("f18", "A miner digs deep underground tunnels in search of", " miner", " logger", " coal", " timber"),
    ("f19", "A logger fells tall pine trees in the forest for", " logger", " rancher", " timber", " beef"),
    ("f20", "A sailor ties heavy knots using thick hemp", " sailor", " clerk", " rope", " tape"),
    ("f21", "An oak tree drops hard brown acorns onto the", " oak", " palm", " ground", " sand"),
    ("f22", "A cactus thrives in hot dry sandy", " cactus", " fern", " deserts", " forests"),
    ("f23", "A whale swims through deep ocean waters as the largest", " whale", " ant", " mammal", " insect"),
    ("f24", "A butterfly emerges with colorful wings from a", " butterfly", " chick", " cocoon", " egg"),
    ("f25", "A kangaroo carries its tiny newborn joey inside a", " kangaroo", " turtle", " pouch", " shell"),
    ("f26", "A turtle pulls its head safely inside its hard", " turtle", " fox", " shell", " den"),
    ("f27", "A squirrel buries acorns to eat during cold", " squirrel", " swallow", " winter", " summer"),
    ("f28", "A giraffe uses its long neck to eat high", " giraffe", " mole", " leaves", " roots"),
    ("f29", "A volcano sends a dark plume of smoke and hot", " volcano", " geyser", " ash", " steam"),
    ("f30", "A rainbow arches across the sky after a sunny", " rainbow", " blizzard", " storm", " freeze"),
]

TWO_HOP_CANDIDATES: List[dict] = [
    dict(
        item_id=name,
        prompt=prompt,
        source=src,
        target=tgt,
        clean_answer=ans,
        target_answer=alt,
    )
    for (name, prompt, src, tgt, ans, alt) in _TWO_HOP_SPECS
]


def partition_disjoint_twohop(
    piloted_items: Sequence[dict],
    require_rank1: bool = True,
    min_alt_rank: int = 11,
) -> List[dict]:
    """Filter strictly and split into tuning/heldout with ZERO concept overlap.

    Builds connected components over (source, target) concept strings so no
    concept ever appears in both tuning and heldout, then balances components
    greedily (preferring heldout slightly when odd so heldout gets >= 50%).
    """
    valid = []
    for it in sorted(piloted_items, key=lambda x: x["item_id"]):
        if it.get("source_tok") is None or it.get("target_tok") is None:
            continue
        if it.get("first_mention_pos") is None:
            continue
        if require_rank1 and int(it["clean_answer_rank"]) != 1:
            continue
        if int(it["clean_alt_rank"]) < int(min_alt_rank):
            continue
        valid.append(dict(it))

    # Connected components by normalized concept string
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for it in valid:
        s = it["source"].strip().lower()
        t = it["target"].strip().lower()
        union(s, t)

    comps: Dict[str, List[dict]] = {}
    for it in valid:
        root = find(it["source"].strip().lower())
        comps.setdefault(root, []).append(it)

    # Sort largest components first for balanced assignment
    comp_list = sorted(comps.values(), key=lambda c: (-len(c), c[0]["item_id"]))
    tu_n, ho_n = 0, 0
    out: List[dict] = []
    for comp in comp_list:
        if ho_n <= tu_n:
            split = "heldout"
            ho_n += len(comp)
        else:
            split = "tuning"
            tu_n += len(comp)
        for it in comp:
            row = dict(it)
            row["split"] = split
            out.append(row)
    return sorted(out, key=lambda x: x["item_id"])


def find_mention_pos(model, prompt: str, concept: str) -> int | None:
    word = concept.strip().lower()
    ch = prompt.lower().find(word)
    if ch < 0:
        return None
    strtoks = model.to_str_tokens(prompt)
    cursor = 0
    for ti, st in enumerate(strtoks):
        if ti == 0:
            continue
        if cursor <= ch < cursor + len(st):
            return ti
        cursor += len(st)
    return None


def build_all_for_model(model_name: str, out_dir: str, require_rank1_twohop: bool = True):
    import torch
    from common import first_token_id, load_tl_model, rank_of, single_token_id

    os.makedirs(out_dir, exist_ok=True)
    model, param_sha = load_tl_model(model_name)

    @torch.no_grad()
    def clean_logprobs(prompt: str):
        toks = model.to_tokens(prompt)
        logits = model(toks)[0, -1].float()
        return torch.log_softmax(logits, dim=-1)

    # 1. Report-swap battery (output rule, strict clean top-10 exclusion)
    report_items = []
    for idx, (cat, frame, members) in enumerate(REPORT_FRAMES):
        lp = clean_logprobs(frame)
        top10 = set(torch.topk(lp, 10).indices.tolist())
        scored = []
        for m in members:
            tid = single_token_id(model, m)
            if tid is not None:
                scored.append((rank_of(lp, tid), m, tid))
        scored.sort()
        if len(scored) < 2:
            continue
        src_rank, src, src_tok = scored[0]
        cands = [(r, m, tid) for (r, m, tid) in scored[1:] if tid not in top10]
        if not cands:
            continue
        tgt_rank, tgt, tgt_tok = cands[0]
        report_items.append(
            dict(
                item_id=f"{cat}-{idx:02d}-output",
                category=cat,
                frame=frame,
                source_rule="output",
                source=src,
                target=tgt,
                source_tok=src_tok,
                target_tok=tgt_tok,
                clean_source_rank=src_rank,
                clean_target_rank=tgt_rank,
                split="tuning" if idx % 2 == 0 else "heldout",
            )
        )

    # 2. Disjoint multi-question country battery (H20b / H20a)
    clean_by_country: Dict[str, dict] = {}
    for country, ans_map in COUNTRY_CATALOG.items():
        ctok = single_token_id(model, " " + country)
        if ctok is None:
            continue
        f_data = {}
        for f, tmpl in COUNTRY_FRAMES.items():
            prompt = tmpl.replace("{X}", country)
            lp = clean_logprobs(prompt)
            a_tok = first_token_id(model, ans_map[f])
            top5_ids = torch.topk(lp, 5).indices.tolist()
            f_data[f] = dict(
                clean_rank=rank_of(lp, a_tok),
                clean_answer_tok=a_tok,
                clean_top5=[model.to_string(i) for i in top5_ids],
                clean_top5_ids=top5_ids,
            )
        clean_by_country[country] = dict(country_tok=ctok, funcs=f_data)

    country_pairs = build_disjoint_country_pairs(clean_by_country, min_scoreable=2, max_clean_rank=3)

    # 3. Scaled rank-1 two-hop battery (H20c)
    piloted_twohop = []
    for cand in TWO_HOP_CANDIDATES:
        src_tok = single_token_id(model, cand["source"])
        tgt_tok = single_token_id(model, cand["target"])
        if src_tok is None or tgt_tok is None:
            continue
        mention = find_mention_pos(model, cand["prompt"], cand["source"])
        if mention is None:
            continue
        lp = clean_logprobs(cand["prompt"])
        a_tok = first_token_id(model, cand["clean_answer"])
        alt_tok = first_token_id(model, cand["target_answer"])
        piloted_twohop.append(
            dict(
                cand,
                source_tok=src_tok,
                target_tok=tgt_tok,
                clean_answer_tok=a_tok,
                target_answer_tok=alt_tok,
                first_mention_pos=mention,
                clean_answer_rank=rank_of(lp, a_tok),
                clean_alt_rank=rank_of(lp, alt_tok),
            )
        )
    twohop_items = partition_disjoint_twohop(
        piloted_twohop, require_rank1=require_rank1_twohop, min_alt_rank=11
    )

    tag = model_name.replace("-", "_")
    for stem, rows in (
        (f"battery_report_{tag}.json", report_items),
        (f"battery_country_disjoint_{tag}.json", country_pairs),
        (f"battery_twohop_rank1_{tag}.json", twohop_items),
    ):
        path = os.path.join(out_dir, stem)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
        tu = sum(1 for r in rows if r["split"] == "tuning")
        ho = sum(1 for r in rows if r["split"] == "heldout")
        print(f"Wrote {stem}: {len(rows)} items (tuning={tu}, heldout={ho})", flush=True)

    meta = dict(
        model=model_name,
        model_param_sha256=param_sha,
        n_eligible_countries=len(clean_by_country),
        n_report=len(report_items),
        n_country_disjoint=len(country_pairs),
        n_twohop_piloted=len(piloted_twohop),
        n_twohop_selected=len(twohop_items),
    )
    with open(os.path.join(out_dir, f"pilot_meta_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gpt2", "gpt2-medium"])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    build_all_for_model(args.model, args.out_dir)


if __name__ == "__main__":
    main()
