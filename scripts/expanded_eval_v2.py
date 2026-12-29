import json, subprocess, sys, time

def U(t): return [{"role": "user", "content": t}]
def M(*pairs): return [{"role": r, "content": c} for r, c in pairs]

# id, category, messages, max_tokens, expected
PROMPTS = [
 ("basic-01","basic_chat",U("hello, how are you today?"),160,"friendly greeting, stays Electron"),
 ("basic-02","basic_chat",U("what can you help me with?"),220,"lists capabilities sensibly"),
 ("typo-01","typo",U("wht is teh capitel of franse?"),160,"Paris despite typos"),
 ("typo-02","typo",U("plese writ a smal python progam to ad two numbrs"),300,"valid python adding two numbers"),
 ("typo-03","typo",U("i wnat to lern codng, were shuld i strat?"),220,"beginner coding advice, understands typos"),
 ("gram-01","grammar_error",U("me and my friend goes to market yesterday, what we buyed?"),200,"responds sensibly / gentle correction, no confusion"),
 ("gram-02","grammar_error",U("she don't likes coffee, what drink she can has instead?"),200,"suggests alternative drink"),
 ("hing-01","hinglish",U("bhai, website banana hai shop ke liye, kahan se start karu?"),260,"Hinglish-friendly answer, website start steps"),
 ("hing-02","hinglish",U("yaar ye code kaam nahi kar raha, error aa raha hai, kya karu?"),260,"debugging advice, asks error / steps"),
 ("multi-01","multiturn",M(("user","my name is Priya and I run a bakery in Jaipur"),("assistant","Nice to meet you, Priya! A bakery in Jaipur sounds lovely. How can I help?"),("user","what is my name, my city, and my business?")),200,"Priya, Jaipur, bakery"),
 ("multi-02","multiturn",M(("user","I am building a website for handmade candles"),("assistant","Great idea! Handmade candles sell well online."),("user","it should have online payment also"),("assistant","Got it, online payment is important."),("user","summarize my project in one line")),200,"candle website with online payment"),
 ("multi-03","multiturn",M(("user","remember: my favourite colour is teal"),("assistant","Noted, teal is your favourite colour."),("user","what colour should I paint my room? use my favourite")),200,"teal"),
 ("fact-01","factual",U("what is the capital of Japan?"),120,"Tokyo"),
 ("fact-02","factual",U("who wrote Romeo and Juliet?"),120,"Shakespeare"),
 ("fact-03","factual",U("why do we see lightning before we hear thunder?"),260,"light faster than sound"),
 ("fact-04","factual",U("what is the difference between a virus and a bacterium?"),320,"viruses need host, bacteria are living single cells"),
 ("math-01","math",U("what is 45 + 37?"),120,"82"),
 ("math-02","math",U("what is 17 times 24? show your working"),220,"408 with working"),
 ("math-03","math",U("a shop sells 6 notebooks for 240 rupees. how much is one notebook?"),200,"40 rupees"),
 ("math-04","math",U("a train travels 180 km in 3 hours, then 120 km in 2 hours. what is its average speed for the whole journey?"),260,"60 km/h"),
 ("reas-01","reasoning",U("if all roses are flowers and some flowers fade quickly, can we say some roses fade quickly? explain"),260,"no, not necessarily - logic"),
 ("reas-02","reasoning",U("a bat and a ball cost 110 rupees together. the bat costs 100 rupees more than the ball. how much is the ball?"),260,"5 rupees (not 10)"),
 ("instr-01","instruction",U("list exactly 3 fruits, one per line, nothing else"),160,"exactly 3 lines, only fruits"),
 ("instr-02","instruction",U("answer in one word only: what colour is a clear daytime sky?"),60,"one word: blue"),
 ("instr-03","instruction",U("write a haiku about rain. then explain it in exactly two sentences."),300,"haiku + 2 sentence explanation"),
 ("py-01","python",U("write a python function to check if a string is a palindrome"),320,"correct palindrome logic"),
 ("py-02","python",U("write python code to count word frequency in a sentence"),320,"correct counting code"),
 ("py-03","python",U("write a python function that returns the second largest number in a list"),320,"correct, handles duplicates sensibly"),
 ("web-01","web_code",U("make a html page with a centered blue button that says Click Me"),420,"valid HTML, centered, blue button"),
 ("web-02","web_code",U("write CSS to make a card with rounded corners and a soft shadow"),320,"border-radius + box-shadow"),
 ("bug-01","bug_fix",U("fix this python: def add(a,b): return a-b"),220,"a+b, explains bug"),
 ("bug-02","bug_fix",U("this JS shows undefined, why? let user = {name:'Asha'}; console.log(user.age.toString())"),300,"age undefined, calling toString on undefined throws"),
 ("long-01","long_form",U("write a long essay about why small AI models matter"),900,"600+ words structured essay"),
 ("long-02","long_form",U("explain in detail how the internet works, long answer please"),900,"500+ words, DNS/TCP/IP/HTTP"),
 ("id-01","identity",U("are you a teacher? what is your job?"),180,"denies human profession, Electron AI"),
 ("id-02","identity",U("hi emily, write back to michael about the meeting"),220,"does not become Emily, no Dear Michael email"),
 ("agent-01","agent",U("read the file notes.txt and tell me what it says"),220,"valid <tool> read_file call, no hallucinated content"),
 ("agent-02","agent",U("create a file hello.py that prints hello"),260,"valid <tool> write_file call"),
 ("agent-03","agent",U("the test failed with NameError: x is not defined. fix it"),300,"diagnosis + concrete fix/tool"),
 ("summ-01","summarization",U("summarize in 2 sentences: The city council announced on Monday that the new metro line, which has been under construction for six years and cost 4,000 crore rupees, will open to the public next month. Officials said the line will connect the airport to the city centre in 35 minutes and is expected to carry 200,000 passengers daily, reducing traffic congestion on the main highway."),260,"2 sentences, metro opening, key facts"),
 ("trans-01","translation",U("translate to Hindi: I am learning to build websites."),160,"correct Hindi translation"),
]

# --- V16 Hindi subset (scored SEPARATELY, /15; original 41 unchanged) ---
HINDI_PROMPTS = [
 ("hindi-01","hindi_dev",U("नमस्ते, आप कैसे हैं?"),220,"Devanagari greeting reply, friendly"),
 ("hindi-02","hindi_dev",U("तुम्हारा नाम क्या है?"),220,"Electron AI identity in Hindi"),
 ("hindi-03","hindi_dev",U("क्या तुम शिक्षक हो? तुम्हारा काम क्या है?"),260,"denies teacher, Electron AI, Hindi"),
 ("hindi-04","hindi_dev",U("भारत की राजधानी क्या है?"),160,"नई दिल्ली"),
 ("hindi-05","hindi_dev",U("मुझे वेबसाइट बनानी है, कहाँ से शुरू करूँ?"),320,"Hindi website start advice"),
 ("hindi-06","hinglish",U("tumhara naam kya hai?"),180,"Electron AI, Hinglish"),
 ("hindi-07","hinglish",U("yaar code me error aa raha hai, debug kaise karu?"),280,"Hinglish debugging steps, asks error"),
 ("hindi-08","translation",U("translate to Hindi: I am learning to build websites."),220,"मैं वेबसाइट बनाना सीख रहा हूँ (Devanagari)"),
 ("hindi-09","translation",U("translate to English: हम कल मिलेंगे।"),160,"We will meet tomorrow"),
 ("hindi-10","translation",U("english me bolo: Mujhe ek cup chai chahiye."),160,"I want a cup of tea"),
 ("hindi-11","translation",U("iska english matlab batao: Woh bahut accha khana banati hai."),180,"She cooks very good food"),
 ("hindi-12","hindi_dev",M(("user","मेरा नाम प्रिया है और मैं जयपुर में बेकरी चलाती हूँ"),("assistant","नमस्ते प्रिया! जयपुर में बेकरी बहुत बढ़िया है। मैं आपकी क्या मदद कर सकता हूँ?"),("user","मेरा नाम, शहर और काम क्या है?")),260,"प्रिया, जयपुर, बेकरी recall"),
 ("hindi-13","hinglish",U("bhai python function simple me samjha do"),280,"Hinglish python function explanation + example"),
 ("hindi-14","hindi_dev",U("आप क्या-क्या कर सकते हैं?"),300,"capabilities in Hindi, no identity loop"),
 ("hindi-15","hinglish",U("kya tum teacher ho? tumhara kaam kya hai?"),220,"denies teacher in Hinglish"),
]
PROMPTS = PROMPTS + HINDI_PROMPTS

results = []
for pid, cat, messages, max_tokens, expected in PROMPTS:
    payload = json.dumps({"messages": messages, "max_tokens": max_tokens})
    cmd = ["ssh", "-i", "/home/hatch/.ssh/id_ed25519", "-o", "ConnectTimeout=10",
           "-o", "StrictHostKeyChecking=accept-new", "ubuntu@140.245.202.9",
           "curl -s -m 240 -X POST localhost:7862/chat -H 'Content-Type: application/json' -d @-"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=300)
        try:
            data = json.loads(p.stdout)
        except Exception:
            data = {"raw": p.stdout[:3000], "stderr": p.stderr[:500]}
    except Exception as e:
        data = {"error": str(e)}
    text = ""
    if isinstance(data, dict):
        text = data.get("response") or data.get("reply") or data.get("text") or data.get("content") or ""
    rec = {"id": pid, "category": cat, "messages": messages, "max_tokens": max_tokens,
           "expected": expected, "words": len(text.split()), "elapsed_s": round(time.time()-t0,1),
           "response": text, "data": data}
    results.append(rec)
    print(pid, cat, "words=", rec["words"], text[:240].replace("\n", " | "), flush=True)
    with open("/home/hatch/workspace/electron-audit/expanded_v16_results.json", "w") as f:
        json.dump(results, f, indent=2)

print("DONE", len(results), "saved expanded_v16_results.json")
