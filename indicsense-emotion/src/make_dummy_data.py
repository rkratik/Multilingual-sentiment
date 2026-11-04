"""Generate a small, synthetic IndicSense emotion dataset.

The generated files are for pipeline smoke-testing and pseudocode walkthroughs
only. They are NOT real annotations and must never be used for evaluation.
"""

import csv
import random
from pathlib import Path


LABELS = ["happiness", "anger", "sadness", "fear", "surprise", "disgust"]

POOL = {
    "happiness": [
        ("aaj bahut khush hoon yaar, exam pass ho gaya!", "Hinglish"),
        ("mazaa aa gaya bhai, match jeet liya humne", "Hinglish"),
        ("best day ever, family ke saath time spend kiya", "Hinglish"),
        ("dil garden garden ho gaya is gaane ko sun kar", "Hinglish"),
        ("thank you so much, aapne meri help ki, bahut acha laga", "Hinglish"),
        ("naya phone mila, bohot exciting hai", "Hinglish"),
        ("shaadi mein full enjoy kiya, sab log nach rahe the", "Hinglish"),
        ("khushi ki koi seema nahi, promotion mil gayi", "Hinglish"),
        ("आज बहुत खुश हूँ, मेरा रिज़ल्ट अच्छा आया", "Hindi"),
        ("আজ অনেক খুশি, পরীক্ষায় ভালো ফল করেছি", "Bengali"),
        ("இன்று மிகவும் சந்தோஷம், நண்பர்களுடன் நேரம் செலவிட்டேன்", "Tamil"),
        ("ఈరోజు చాలా సంతోషంగా ఉంది, కుటుంబంతో గడిపాను", "Telugu"),
    ],
    "anger": [
        ("yaar yeh traffic bilkul bardaasht nahi ho raha, gussa aa raha hai", "Hinglish"),
        ("tumne phir se mera phone kyun dekha? bahut gussa hai mujhe", "Hinglish"),
        ("kya bakwaas hai, itni der kyun lagayi?", "Hinglish"),
        ("main itna gussa hoon ki bol nahi sakta", "Hinglish"),
        ("bakwas service, complaint kar di hai maine", "Hinglish"),
        ("usne mujhe dhoka diya, ab main naraz hoon", "Hinglish"),
        ("yaar yeh log bilkul pagal kar rahe hain mujhe", "Hinglish"),
        ("itni garmi mein AC kharab hai, sar phata ja raha hai gusse se", "Hinglish"),
        ("मुझे तुम पर बहुत गुस्सा है, बार-बार झूठ क्यों बोलते हो", "Hindi"),
        ("আমার খুব রাগ হচ্ছে, তুমি বারবার দেরি করছ", "Bengali"),
        ("எனக்கு மிகவும் கோபமாக இருக்கிறது, நீ ஏன் தாமதம் செய்கிறாய்", "Tamil"),
        ("నాకు చాలా కోపం వస్తోంది, మీరు ఎందుకు ఆలస్యం చేస్తున్నారు", "Telugu"),
    ],
    "sadness": [
        ("aaj bahut udaas hoon, kisi se baat karne ka mann nahi", "Hinglish"),
        ("dil dukha hai, dost ne block kar diya", "Hinglish"),
        ("rona aa raha hai, kuch samajh nahi aa raha", "Hinglish"),
        ("akela mehsoos ho raha hai aaj", "Hinglish"),
        ("papa ki tabiyat kharab hai, bahut tension aur dukh hai", "Hinglish"),
        ("mujhe purani yaadein yaad aa rahi hain, dil bhar aaya", "Hinglish"),
        ("aaj koi mujhse baat nahi kar raha, bohot bura lag raha hai", "Hinglish"),
        ("breakup ke baad kuch acha nahi lag raha", "Hinglish"),
        ("आज बहुत दुखी हूँ, मेरा दिल टूट गया है", "Hindi"),
        ("আজ খুব দুঃখ পাচ্ছি, কেউ আমার সাথে কথা বলছে না", "Bengali"),
        ("இன்று மிகவும் வருத்தமாக இருக்கிறது, யாரும் என்னுடன் பேசவில்லை", "Tamil"),
        ("ఈరోజు చాలా బాధగా ఉంది, ఎవరూ నాతో మాట్లాడడం లేదు", "Telugu"),
    ],
    "fear": [
        ("raat ko akela ghar mein hoon, dar lag raha hai", "Hinglish"),
        ("exam ka result aa raha hai, bahut nervous hoon", "Hinglish"),
        ("sapne mein bhoot dekha, ab bhi darr lag raha hai", "Hinglish"),
        ("raat ko bahar jaane se darr lagta hai", "Hinglish"),
        ("dil zor se dhadak raha hai, kuch ho jayega kya", "Hinglish"),
        ("andhere mein akela jaana pad raha hai, bohot dar lag raha hai", "Hinglish"),
        ("height se neeche dekh kar chakkar aa rahe hain, darr lagta hai", "Hinglish"),
        ("kal presentation hai, bahut ghabrahat ho rahi hai", "Hinglish"),
        ("अंधेरे में अकेले जाने से बहुत डर लगता है", "Hindi"),
        ("রাতে একা বাড়িতে থাকতে খুব ভয় লাগে", "Bengali"),
        ("இரவில் தனியாக இருப்பதற்கு மிகவும் பயமாக இருக்கிறது", "Tamil"),
        ("రాత్రి ఒంటరిగా ఉండటం చాలా భయంగా ఉంది", "Telugu"),
    ],
    "surprise": [
        ("arre wah! tumne toh kamaal kar diya", "Hinglish"),
        ("kya baat hai, itni jaldi aa gaye?", "Hinglish"),
        ("wow, yeh toh bilkul unexpected tha", "Hinglish"),
        ("mujhe toh socha bhi nahi tha ki tum jeet jaoge", "Hinglish"),
        ("acha! aisa kab hua?", "Hinglish"),
        ("arre yaar, itna bada surprise de diya tumne", "Hinglish"),
        ("kya? tumne sach mein aisa kiya?", "Hinglish"),
        ("oh my god, yeh kaise possible hua", "Hinglish"),
        ("अरे वाह! यह तो बिल्कुल अचानक हो गया", "Hindi"),
        ("আরে বাহ! এটা তো একদম অপ্রত্যাশিত", "Bengali"),
        ("ஆச்சரியம்! இது முற்றிலும் எதிர்பாராதது", "Tamil"),
        ("ఆశ్చర్యం! ఇది పూర్తిగా ఊహించనిది", "Telugu"),
    ],
    "disgust": [
        ("yeh khana bilkul ganda hai, kha nahi sakta", "Hinglish"),
        ("uski harkatein bahut ghinouni lagti hain", "Hinglish"),
        ("kya ganda mazaak tha, bilkul bakwaas", "Hinglish"),
        ("is tarah ki gandi baatein mat karo", "Hinglish"),
        ("mujhe is smell se nafrat hai", "Hinglish"),
        ("yeh video dekh kar ulti aa rahi hai", "Hinglish"),
        ("kitna gandh faila hua hai yahan, bilkul ghin aati hai", "Hinglish"),
        ("aisa bekaar aur ghatiya kaam mat karo", "Hinglish"),
        ("यह खाना बहुत घटिया है, बिल्कुल नहीं खा सकता", "Hindi"),
        ("এই খাবারটা খুব খারাপ, একদম খাওয়া যায় না", "Bengali"),
        ("இந்த உணவு மிகவும் மோசமாக உள்ளது, சாப்பிட முடியவில்லை", "Tamil"),
        ("ఈ ఆహారం చాలా అసహ్యంగా ఉంది, తినలేను", "Telugu"),
    ],
}

SPLIT_SIZES = {"train": 8, "dev": 2, "test": 2}


def stratified_split(pool, seed=42):
    rng = random.Random(seed)
    splits = {name: [] for name in SPLIT_SIZES}
    for label in LABELS:
        examples = list(pool[label])
        rng.shuffle(examples)
        cursor = 0
        for name, size in SPLIT_SIZES.items():
            for text, language_label in examples[cursor:cursor + size]:
                splits[name].append(
                    {"text": text, "label": label, "language_label": language_label}
                )
            cursor += size
    return splits


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["id", "text", "label", "language_label"]
        )
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({"id": f"dummy_{i:04d}", **row})


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "dummy"
    out.mkdir(parents=True, exist_ok=True)

    for name, rows in stratified_split(POOL).items():
        path = out / f"dummy_{name}.csv"
        write_csv(path, rows)
        counts = {label: sum(r["label"] == label for r in rows) for label in LABELS}
        print(f"{path.name}: {len(rows)} rows {counts}")


if __name__ == "__main__":
    main()
