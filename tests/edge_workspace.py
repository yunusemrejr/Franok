"""Exercise real app routing, downloads and switches with deterministic capability probes."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright, expect


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def exercise(browser, url, out, width):
    errors, weights, thread_requests = [], [], []
    page = browser.new_page(
        viewport={"width": width, "height": 780 if width == 360 else 840},
        reduced_motion="reduce",
    )
    page.set_default_timeout(7000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    dictionaries = []
    page.on("request", lambda r: dictionaries.append(r.url.split("/")[-1]) if "/franok1/lex-" in r.url else None)
    page.on(
        "request",
        lambda r: weights.append(r.url) if "huggingface.co/" in r.url else None,
    )
    page.on("request", lambda r: thread_requests.append(r.url) if r.url.endswith("/thread-worker.mjs") else None)
    # Probe only. No GPU generation is claimed or needed to answer these source questions.
    page.add_init_script(
        "Object.defineProperty(navigator,'gpu',{value:{requestAdapter:async()=>({})}})"
    )

    def shot(name):
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth && workspace.scrollWidth <= workspace.clientWidth"
        ), name
        page.screenshot(path=out / f"{name}-{width}.png", animations="disabled")

    def send(text, contains):
        page.fill("#draft", text)
        page.click("#send")
        expect(page.locator("#send")).to_be_enabled(timeout=35000 if url.startswith("https:") else 5000)
        reply = page.locator(".message.assistant").last
        expect(reply).to_contain_text(contains)
        print(width, text, reply.inner_text()[:86], flush=True)

    page.goto(url)
    expect(page.locator("#model-select")).to_have_value("franok-1-255m")
    expect(page.locator("#keys-format")).to_be_hidden()
    expect(page.locator("#starts")).to_contain_text("Find a word")
    shot("edge")
    page.fill("#draft", "Keep my draft")
    page.click("#compare")
    shot("compare")
    page.locator("#model-list button").last.click()
    expect(page.locator("#draft")).to_have_value("Keep my draft")
    expect(page.locator("#welcome h1")).to_have_text("Franok 2 Logic")
    page.click("button[data-format=q8]")
    expect(page.locator("#starts")).not_to_contain_text("Find a word")
    shot("logic")
    page.select_option("#model-select", "v2")
    expect(page.locator("#keys-format")).to_be_visible()
    page.click("button[data-format=q4]")
    shot("v2")
    page.click(".rail [data-view=inside]")
    expect(page.locator("#read-form")).to_be_visible()
    assert page.locator(".params tbody tr").evaluate_all(
        "rows => rows.map(row => getComputedStyle(row).getPropertyValue('--d').trim())"
    ) == [".569", ".677", ".275", ".101", "1", ".022"]
    shot("classic-guide")
    page.select_option("#model-select", "franok-1-255m")
    expect(page.locator("#edge-guide")).to_be_visible()
    expect(page.locator("#read-form")).to_be_hidden()
    shot("edge-guide")
    page.locator("#dictionary-credits summary").click()
    expect(page.locator("#dictionary-credits")).to_contain_text("Princeton University")
    page.locator("#dictionary-credits summary").scroll_into_view_if_needed()
    shot("credits")
    page.click(".rail [data-view=get]")
    shot("downloads")
    page.click(".rail [data-view=chat]")
    expect(page.locator("#draft")).to_have_value("Keep my draft")
    page.click("#controls")
    shot("controls")
    page.click("#prefs [data-close]")
    send("What is the capital of Japan?", "Tokyo")
    send("18 × 24 + 7", "439")
    assert not thread_requests, thread_requests
    send("Fotosentez nedir?", "Fotosentez")
    page.select_option("#answer-mode", "sources")
    send("My expedition code is Vega-09.", "This conversation")
    send("What was my expedition code?", "Vega-09")
    expect(page.locator(".message.assistant").last.locator(".source")).to_be_visible()
    shot("quotes")
    send("Change the expedition code to Lake-55.", "This conversation")
    send("What is my expedition code?", "“Lake-55”")
    expect(page.locator(".message.assistant").last.locator(".source")).to_have_text("Go to turn 11")
    shot("corrected")
    send("Forget my expedition code.", "original messages")
    send("What was my expedition code?", "No source")
    shot("retracted")
    send("Why is ice able to float?", "ice is less dense than liquid water")
    reference = page.locator(".message.assistant").last.locator(".local-reference")
    reference.locator("summary").click()
    expect(reference).to_contain_text("Why does ice float on water?")
    expect(reference.locator("p")).to_be_in_viewport(ratio=0.95)
    shot("reference")
    send("Which person invented JavaScript?", "Brendan Eich")
    send("Çanakkale Savaşı hangi yıllarda yaşandı?", "1915-1916")
    expect(page.locator(".message.assistant").last.locator(".local-reference summary")).to_have_text("Yerel kaynağı göster")
    shot("reference-tr")
    page.select_option("#answer-mode", "auto")
    send("What is my passport number?", "No source")
    expect(page.locator("button.retry")).to_be_enabled()
    shot("missing")
    send("Which model are you?", "Franok-1 · WebGPU")
    send("Source: The night train leaves at 22:10. The day train leaves at 09:30.", "Ask a question")
    send("According to the source, when does the night train leave?", "22:10")
    quote = page.locator(".message.assistant").last
    expect(quote).not_to_contain_text("09:30")
    expect(quote.locator(".source")).to_be_visible()
    shot("passage")
    send("According to the source, who drives the night train?", "clear answer")
    send("Forget the source.", "stop using")
    send("According to the source, when does the night train leave?", "Paste a passage")
    send("Kaynak: Kütüphane saat 09.00’da açılıyor. Müze saat 10.30’da açılıyor.\nSoru: Müze saat kaçta açılıyor?", "10.30")
    shot("passage-tr")
    send("Which surname was hidden in the unmarked folder at noon?", "No source")
    page.select_option("#model-select","v2-logic")
    send("What can you do?", "Franok 2 Logic · WebAssembly")
    shot("identity")
    page.select_option("#model-select","franok-1-255m")
    assert not dictionaries, dictionaries
    page.select_option("#answer-mode", "sources")
    send("Define barometer.", "atmospheric pressure")
    page.locator(".message.assistant").last.locator(".local-reference summary").click()
    expect(page.locator(".message.assistant").last).to_contain_text("oewn-")
    expect(page.locator(".message.assistant").last.locator(".local-reference p")).to_be_in_viewport(ratio=0.95)
    shot("dictionary")
    send("What do you call a person who makes maps?", "cartographer")
    expect(page.locator(".message.assistant").last).to_contain_text("Possible match")
    send("Who was Marie Curie?", "Nobel")
    shot("clues")
    send("What about a neutron star?", "gravity")
    send("Compare a meteor and a meteorite.", "meteorite")
    shot("contrast")
    send("Kırağı ne demek?", "Su buğusunun")
    send("Bulutsu ne demek?", "gaz ve tozlardan")
    shot("dictionary-tr")
    send("Kalbin hareketlerini dinlemeye yarayan alete ne denir?", "stetoskop")
    expect(page.locator(".message.assistant").last).to_contain_text("Olası eşleşme")
    shot("clues-tr")
    send("Bulut bilişim nedir?", "Local notes")
    assert sorted(dictionaries) == sorted(["lex-en-index.bin","lex-en.bin","lex-tr-index.bin","lex-tr.bin"]), dictionaries
    page.select_option("#answer-mode", "auto")
    page.click("#find")
    page.fill("#query", "Vega")
    expect(page.locator("#matches button").first).to_be_visible()
    shot("search")
    page.click("#search [data-close]")
    page.click("#actions")
    shot("manage")
    page.click("#deletechat")
    shot("confirm")
    page.keyboard.press("Escape")
    page.click("#theme")
    page.click("#menu")
    shot("sessions")
    page.click("#new")
    shot("dark")
    page.locator("#starts button").first.click()
    expect(page.locator(".message.assistant").last).to_contain_text("22:10")
    expect(page.locator(".message.assistant").last).not_to_contain_text("09:30")
    page.click("#menu")
    page.click("#new")
    page.locator("#starts button").filter(has_text="Find a word").click()
    expect(page.locator(".message.assistant").last).to_contain_text("cartographer", timeout=35000)
    shot("starter")
    page.click("#menu")
    page.click("#new")
    page.fill("#draft", "Save this")
    page.wait_for_timeout(250)
    page.reload()
    expect(page.locator("#draft")).to_have_value("Save this")
    # Stall just the worker transport to test cancelling a pending download.
    page.route(
        "**/franok1-worker.mjs",
        lambda route: route.fulfill(
            content_type="text/javascript",
            body="""export function createFranok1Client() {
          return { postMessage(){ this.onmessage({data:{type:'download',pct:21}}); }, terminate(){} };
        }""",
        ),
    )
    page.select_option("#answer-mode", "raw")
    expect(page.locator("#starts")).not_to_contain_text("Find a word")
    page.click("#send")
    expect(page.locator("#status")).to_contain_text("21%")
    shot("loading")
    page.click("#stop")
    expect(page.locator("#draft")).to_have_value("Save this")
    expect(page.locator("#model-select")).to_be_enabled()
    shot("stopped")
    assert not weights, weights
    assert not errors, errors
    page.close()
    page = browser.new_page(viewport={"width": width, "height": 780})
    page.add_init_script("Object.defineProperty(navigator,'gpu',{value:undefined})")
    page.goto(url)
    expect(page.locator("#model-select")).to_have_value("v2")
    page.click("#compare")
    expect(page.locator("#model-list button").first).to_be_disabled()
    shot("fallback")
    page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--url")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory="web"))
    Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", chromium_sandbox=True)
        for w in [360, 1300]:
            exercise(
                browser,
                args.url or f"http://127.0.0.1:{server.server_port}/",
                args.output,
                w,
            )
        browser.close()
    server.shutdown()
