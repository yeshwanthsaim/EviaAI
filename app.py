"""
Evia AI — Flask app for Milan AI Week Hackathon
Single endpoint: POST /chat
  - Takes user message + sidebar values
  - Calls Google Gemini 2.5 Flash image generation
  - Returns base64 image shown directly in the UI above the chat
"""

import base64
import os

from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS
from google import genai
from google.genai import types

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyAW9eTsNiMOle914uaTQ6jUTjRNC5eILkY")
GEMINI_MODEL   = "gemini-2.5-flash-image"

# ══════════════════════════════════════════════════════════════════════════════
# HTML UI
# ══════════════════════════════════════════════════════════════════════════════

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Evia AI — From Imagination to Ornament</title>
  <link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=Cinzel:wght@400;600&family=Jost:wght@200;300;400&display=swap" rel="stylesheet"/>
  <style>
    :root {
      --gold:#c9a84c; --gold-light:#e8c97a; --gold-dim:#7a6030;
      --black:#0a0905; --surface:#100e08; --surface2:#181510;
      --border:rgba(201,168,76,.18); --text:#e8e0cc; --muted:#7a7060; --radius:4px;
    }
    *{margin:0;padding:0;box-sizing:border-box;}
    body{background:var(--black);color:var(--text);font-family:"Jost",sans-serif;min-height:100vh;overflow-x:hidden;}
    body::before{
      content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
      background:radial-gradient(ellipse 60% 40% at 70% 20%,rgba(201,168,76,.07) 0%,transparent 70%),
                 radial-gradient(ellipse 40% 60% at 20% 80%,rgba(201,168,76,.04) 0%,transparent 70%);
    }
    header{
      position:relative;z-index:10;display:flex;align-items:center;justify-content:space-between;
      padding:20px 40px;border-bottom:1px solid var(--border);
      backdrop-filter:blur(10px);background:rgba(10,9,5,.85);
    }
    .logo{font-family:"Cormorant Garamond",serif;font-size:26px;font-weight:600;color:var(--gold);letter-spacing:.04em;}
    .logo span{font-style:italic;color:var(--gold-light);}
    .tagline{font-family:"Cinzel",serif;font-size:9px;letter-spacing:.28em;color:var(--gold-dim);text-transform:uppercase;}

    /* Layout */
    .app{position:relative;z-index:1;display:grid;grid-template-columns:340px 1fr;height:calc(100vh - 63px);}

    /* Sidebar */
    .sidebar{border-right:1px solid var(--border);display:flex;flex-direction:column;overflow:hidden;background:var(--surface);}
    .sidebar-header{padding:22px 26px 16px;border-bottom:1px solid var(--border);}
    .sidebar-header h2{font-family:"Cinzel",serif;font-size:10px;letter-spacing:.22em;color:var(--gold);margin-bottom:6px;}
    .sidebar-header p{font-size:12px;color:var(--muted);line-height:1.6;}
    .design-form{padding:20px 26px;display:flex;flex-direction:column;gap:15px;flex:1;overflow-y:auto;}
    .field-group{display:flex;flex-direction:column;gap:6px;}
    label{font-family:"Cinzel",serif;font-size:8.5px;letter-spacing:.2em;color:var(--gold-dim);text-transform:uppercase;}
    input,textarea,select{
      background:var(--surface2);border:1px solid var(--border);color:var(--text);
      font-family:"Jost",sans-serif;font-size:13px;padding:9px 13px;
      border-radius:var(--radius);outline:none;transition:border-color .2s;width:100%;
    }
    input:focus,textarea:focus,select:focus{border-color:var(--gold);}
    select option{background:var(--surface2);}
    .chips{display:flex;flex-wrap:wrap;gap:6px;}
    .chip{
      padding:5px 11px;border:1px solid var(--border);border-radius:20px;
      font-size:11px;font-family:"Jost",sans-serif;color:var(--muted);
      cursor:pointer;transition:all .18s;user-select:none;background:transparent;
    }
    .chip:hover{border-color:var(--gold);color:var(--gold-light);}
    .chip.active{border-color:var(--gold);background:rgba(201,168,76,.12);color:var(--gold-light);}
    .sidebar-note{
      font-size:11px;color:var(--muted);line-height:1.6;
      padding:10px 14px;background:rgba(201,168,76,.05);
      border:1px solid var(--border);border-radius:var(--radius);
    }
    .sidebar-note strong{color:var(--gold-dim);}

    /* Canvas */
    .canvas{display:flex;flex-direction:column;overflow:hidden;}

    /* Image preview */
    .image-preview-area{
      flex:1;overflow-y:auto;padding:28px 36px;
      display:flex;flex-direction:column;gap:16px;
      background:var(--black);
    }
    .empty-state{
      flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;
      gap:14px;color:var(--muted);min-height:200px;
    }
    .empty-ornament{font-size:50px;opacity:.14;animation:pulse 3s ease-in-out infinite;}
    @keyframes pulse{0%,100%{opacity:.11}50%{opacity:.2}}
    .empty-state h3{font-family:"Cormorant Garamond",serif;font-size:22px;font-style:italic;color:var(--muted);}
    .empty-state p{font-size:12px;text-align:center;max-width:300px;line-height:1.8;}

    .generated-image-card{
      background:var(--surface);border:1px solid var(--border);border-radius:6px;
      overflow:hidden;animation:fadeSlide .45s ease forwards;flex-shrink:0;
    }
    @keyframes fadeSlide{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}

    /* Scrollable image viewport — fixed height, scroll when zoomed */
    .image-viewport{
      width:100%;height:420px;overflow:auto;background:var(--surface2);
      border-radius:6px 6px 0 0;cursor:grab;position:relative;
    }
    .image-viewport:active{cursor:grabbing;}
    .image-viewport::-webkit-scrollbar{width:4px;height:4px;}
    .image-viewport::-webkit-scrollbar-thumb{background:var(--gold-dim);border-radius:2px;}
    .image-viewport::-webkit-scrollbar-track{background:transparent;}
    .image-viewport img{
      display:block;transition:width .2s ease,height .2s ease;
      /* width/height set dynamically by JS */
    }

    /* Zoom toolbar */
    .zoom-toolbar{
      display:flex;align-items:center;justify-content:center;gap:10px;
      padding:9px 18px;border-bottom:1px solid var(--border);
      background:var(--surface);
    }
    .zoom-btn{
      background:var(--surface2);border:1px solid var(--border);color:var(--gold);
      width:28px;height:28px;border-radius:var(--radius);
      display:flex;align-items:center;justify-content:center;
      cursor:pointer;font-size:16px;line-height:1;transition:all .15s;user-select:none;
    }
    .zoom-btn:hover{background:rgba(201,168,76,.12);border-color:var(--gold);}
    .zoom-level{
      font-family:"Cinzel",serif;font-size:9px;letter-spacing:.18em;
      color:var(--gold-dim);min-width:38px;text-align:center;
    }
    .zoom-reset{
      background:transparent;border:1px solid var(--border);color:var(--muted);
      padding:4px 10px;border-radius:var(--radius);font-family:"Cinzel",serif;
      font-size:8px;letter-spacing:.15em;cursor:pointer;transition:all .15s;
    }
    .zoom-reset:hover{border-color:var(--gold);color:var(--gold);}

    .image-card-caption{
      padding:12px 18px;display:flex;align-items:center;justify-content:space-between;
    }
    .image-card-prompt{font-size:12px;color:var(--muted);font-style:italic;flex:1;padding-right:12px;line-height:1.5;}
    .image-card-meta{font-family:"Cinzel",serif;font-size:8px;letter-spacing:.18em;color:var(--gold-dim);white-space:nowrap;}
    .image-card-badge{display:flex;gap:6px;padding:0 18px 14px;flex-wrap:wrap;}
    .badge{padding:3px 9px;border:1px solid var(--border);border-radius:12px;font-size:10px;color:var(--muted);}

    /* Chat */
    .chat-panel{
      border-top:1px solid var(--border);background:var(--surface);
      display:flex;flex-direction:column;height:300px;flex-shrink:0;
    }
    .chat-header{padding:11px 22px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:9px;}
    .chat-header-dot{width:6px;height:6px;border-radius:50%;background:var(--gold);animation:blink 2s ease-in-out infinite;}
    @keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
    .chat-header h3{font-family:"Cinzel",serif;font-size:9px;letter-spacing:.2em;color:var(--gold-dim);}
    .chat-messages{flex:1;overflow-y:auto;padding:12px 22px;display:flex;flex-direction:column;gap:9px;}
    .message{display:flex;gap:9px;animation:fadeSlide .3s ease;}
    .message.user{flex-direction:row-reverse;}
    .message-avatar{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:10px;flex-shrink:0;margin-top:2px;}
    .message.ai .message-avatar{background:rgba(201,168,76,.13);border:1px solid var(--border);color:var(--gold);}
    .message.user .message-avatar{background:rgba(201,168,76,.22);color:#0a0905;font-family:"Cinzel",serif;font-size:9px;}
    .message-bubble{max-width:80%;padding:9px 13px;border-radius:4px;font-size:12.5px;line-height:1.6;}
    .message.ai .message-bubble{background:var(--surface2);border:1px solid var(--border);color:var(--text);border-radius:0 4px 4px 4px;}
    .message.user .message-bubble{background:rgba(201,168,76,.09);border:1px solid rgba(201,168,76,.28);color:var(--gold-light);border-radius:4px 0 4px 4px;}
    .typing-indicator{display:flex;gap:4px;padding:10px 13px;background:var(--surface2);border:1px solid var(--border);border-radius:0 4px 4px 4px;width:fit-content;}
    .typing-dot{width:5px;height:5px;border-radius:50%;background:var(--gold);animation:bounce 1.2s ease-in-out infinite;}
    .typing-dot:nth-child(2){animation-delay:.2s}.typing-dot:nth-child(3){animation-delay:.4s}
    @keyframes bounce{0%,60%,100%{transform:translateY(0)}30%{transform:translateY(-5px)}}
    .chat-input-row{padding:10px 22px;border-top:1px solid var(--border);display:flex;gap:9px;}
    .chat-input{
      flex:1;background:var(--surface2);border:1px solid var(--border);color:var(--text);
      font-family:"Jost",sans-serif;font-size:12.5px;padding:8px 13px;
      border-radius:var(--radius);outline:none;transition:border-color .2s;
    }
    .chat-input:focus{border-color:var(--gold);}
    .btn-send{
      background:var(--gold);border:none;color:#0a0905;
      width:34px;height:34px;border-radius:var(--radius);
      cursor:pointer;display:flex;align-items:center;justify-content:center;transition:opacity .2s;flex-shrink:0;
    }
    .btn-send:hover{opacity:.84;}
    .btn-send:disabled{opacity:.4;cursor:not-allowed;}
    ::-webkit-scrollbar{width:3px;}
    ::-webkit-scrollbar-track{background:transparent;}
    ::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px;}
  </style>
</head>
<body>

<header>
  <div>
    <div class="logo">Evia <span>AI</span></div>
    <div class="tagline">From Imagination to Ornament</div>
  </div>
  <div class="tagline" style="text-align:right">Milan AI Week 2026</div>
</header>

<div class="app">

  <!-- Sidebar -->
  <aside class="sidebar">
    <div class="sidebar-header">
      <h2>Design Parameters</h2>
      <p>Select your preferences — they are woven into every design you request in the chat.</p>
    </div>
    <div class="design-form">

      <div class="field-group">
        <label>Piece Type</label>
        <select id="pieceType">
          <option value="ring">Ring</option>
          <option value="necklace">Necklace</option>
          <option value="bracelet">Bracelet</option>
          <option value="earrings">Earrings</option>
          <option value="brooch / pendant">Brooch / Pendant</option>
        </select>
      </div>

      <div class="field-group">
        <label>Aesthetic Style</label>
        <div class="chips" id="styleChips">
          <div class="chip active" data-val="Art Nouveau">Art Nouveau</div>
          <div class="chip" data-val="Geometric">Geometric</div>
          <div class="chip" data-val="Organic">Organic</div>
          <div class="chip" data-val="Minimalist">Minimalist</div>
          <div class="chip" data-val="Maximalist">Maximalist</div>
          <div class="chip" data-val="Cultural Heritage">Cultural Heritage</div>
          <div class="chip" data-val="Futuristic">Futuristic</div>
          <div class="chip" data-val="Celestial">Celestial</div>
        </div>
      </div>

      <div class="field-group">
        <label>Material</label>
        <div class="chips" id="materialChips">
          <div class="chip active" data-val="Sterling Silver">Sterling Silver</div>
          <div class="chip" data-val="Yellow Gold">Yellow Gold</div>
          <div class="chip" data-val="Rose Gold">Rose Gold</div>
          <div class="chip" data-val="White Gold">White Gold</div>
        </div>
      </div>

      <div class="field-group">
        <label>Occasion</label>
        <select id="occasionSelect">
          <option>Everyday Wear</option>
          <option>Special Event</option>
          <option>Wedding</option>
          <option>Creator / Shoot</option>
          <option>Gift</option>
          <option>Cultural Festival</option>
        </select>
      </div>

      <div class="field-group">
        <label>Stone / Accent (optional)</label>
        <input type="text" id="stoneInput" placeholder="e.g. Moonstone, Sapphire, None…"/>
      </div>

      <div class="sidebar-note">
        <strong>Tip:</strong> Type your jewellery idea in the chat below. Your selections above are automatically included in the Gemini image prompt.
      </div>

    </div>
  </aside>

  <!-- Main -->
  <main class="canvas">

    <!-- Generated images appear here -->
    <div class="image-preview-area" id="imagePreviewArea">
      <div class="empty-state" id="emptyState">
        <div class="empty-ornament">◈</div>
        <h3>Your atelier awaits</h3>
        <p>Describe your jewellery vision in the chat below — generated designs will appear here.</p>
      </div>
    </div>

    <!-- Chat -->
    <div class="chat-panel">
      <div class="chat-header">
        <div class="chat-header-dot"></div>
        <h3>Evia AI — Describe Your Vision · Powered by Gemini</h3>
      </div>
      <div class="chat-messages" id="chatMessages">
        <div class="message ai">
          <div class="message-avatar">✦</div>
          <div class="message-bubble">
            Buongiorno. I'm your AI jewellery designer. Tell me what you'd like — "a delicate ring with jasmine vines and moonstone", "a bold geometric silver bracelet" — and Gemini will generate it instantly.
          </div>
        </div>
      </div>
      <div class="chat-input-row">
        <input
          class="chat-input" id="chatInput"
          placeholder="e.g. A delicate ring with jasmine flowers and moonstone…"
          onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendChat();}"
        />
        <button class="btn-send" id="sendBtn" onclick="sendChat()">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
            <line x1="22" y1="2" x2="11" y2="13"/>
            <polygon points="22 2 15 22 11 13 2 9 22 2"/>
          </svg>
        </button>
      </div>
    </div>

  </main>
</div>

<script>
  // Sidebar state
  let activeStyles   = ["Art Nouveau"];
  let activeMaterial = "Sterling Silver";

  document.querySelectorAll("#styleChips .chip").forEach(c => {
    c.addEventListener("click", () => {
      c.classList.toggle("active");
      const val = c.dataset.val;
      if (activeStyles.includes(val)) activeStyles = activeStyles.filter(s => s !== val);
      else activeStyles.push(val);
    });
  });

  document.querySelectorAll("#materialChips .chip").forEach(c => {
    c.addEventListener("click", () => {
      document.querySelectorAll("#materialChips .chip").forEach(x => x.classList.remove("active"));
      c.classList.add("active");
      activeMaterial = c.dataset.val;
    });
  });

  // Send chat message → /chat → show image
  async function sendChat() {
    const input   = document.getElementById("chatInput");
    const userMsg = input.value.trim();
    if (!userMsg) return;

    input.value = "";
    addMessage("user", userMsg);

    const sendBtn = document.getElementById("sendBtn");
    sendBtn.disabled = true;
    const typingEl = addTyping();

    const pieceType = document.getElementById("pieceType").value;
    const occasion  = document.getElementById("occasionSelect").value;
    const stone     = document.getElementById("stoneInput").value.trim();

    try {
      const res = await fetch("/chat", {
        method : "POST",
        headers: { "Content-Type": "application/json" },
        body   : JSON.stringify({
          message  : userMsg,
          pieceType: pieceType,
          styles   : activeStyles,
          material : activeMaterial,
          occasion : occasion,
          stone    : stone
        })
      });

      const data = await res.json();
      typingEl.remove();

      if (data.error) {
        addMessage("ai", "⚠ " + data.error);
      } else {
        addMessage("ai", data.reply || "Here is your design ✦");
        if (data.image_b64) {
          showGeneratedImage(data.image_b64, userMsg, pieceType, activeMaterial, activeStyles, stone);
        }
      }
    } catch (err) {
      typingEl.remove();
      addMessage("ai", "An error occurred — please try again.");
      console.error(err);
    }

    sendBtn.disabled = false;
  }

  // Render the image card above the chat — with zoom in/out + scroll
  function showGeneratedImage(b64, prompt, pieceType, material, styles, stone) {
    document.getElementById("emptyState")?.remove();

    const area   = document.getElementById("imagePreviewArea");
    const cardId = "card-" + Date.now();
    const card   = document.createElement("div");
    card.className = "generated-image-card";
    card.id = cardId;

    const badges = [pieceType, material, ...styles, stone].filter(Boolean);
    const time   = new Date().toLocaleTimeString([], { hour:"2-digit", minute:"2-digit" });

    card.innerHTML = `
      <div class="zoom-toolbar">
        <button class="zoom-btn" onclick="adjustZoom('${cardId}', -0.15)" title="Zoom out">−</button>
        <span class="zoom-level" id="zoom-label-${cardId}">100%</span>
        <button class="zoom-btn" onclick="adjustZoom('${cardId}', +0.15)" title="Zoom in">+</button>
        <button class="zoom-reset" onclick="resetZoom('${cardId}')" title="Reset zoom">FIT</button>
      </div>
      <div class="image-viewport" id="viewport-${cardId}">
        <img id="img-${cardId}" src="data:image/png;base64,${b64}" alt="Generated jewellery design"/>
      </div>
      <div class="image-card-caption">
        <div class="image-card-prompt">"${escapeHtml(prompt)}"</div>
        <div class="image-card-meta">${time}</div>
      </div>
      <div class="image-card-badge">
        ${badges.map(b => `<span class="badge">${escapeHtml(b)}</span>`).join("")}
      </div>`;

    area.prepend(card);
    area.scrollTop = 0;

    // Init zoom state per card
    zoomState[cardId] = { scale: 1.0 };

    // Once image loads, set its natural width to fill the viewport at 100%
    const img = document.getElementById("img-" + cardId);
    img.onload = () => applyZoom(cardId);
    if (img.complete) applyZoom(cardId);
  }

  // Per-card zoom state
  const zoomState = {};
  const ZOOM_MIN  = 0.3;
  const ZOOM_MAX  = 4.0;

  function applyZoom(cardId) {
    const viewport = document.getElementById("viewport-" + cardId);
    const img      = document.getElementById("img-" + cardId);
    const label    = document.getElementById("zoom-label-" + cardId);
    if (!viewport || !img) return;

    const scale       = zoomState[cardId].scale;
    const viewW       = viewport.clientWidth;   // available CSS width
    const naturalW    = img.naturalWidth  || viewW;
    const naturalH    = img.naturalHeight || 420;
    const ratio       = naturalH / naturalW;

    // At scale=1 the image fills the viewport width exactly
    const newW = Math.round(viewW * scale);
    const newH = Math.round(newW * ratio);

    img.style.width  = newW + "px";
    img.style.height = newH + "px";
    label.textContent = Math.round(scale * 100) + "%";
  }

  function adjustZoom(cardId, delta) {
    const state = zoomState[cardId];
    if (!state) return;
    state.scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, state.scale + delta));
    applyZoom(cardId);
  }

  function resetZoom(cardId) {
    if (!zoomState[cardId]) return;
    zoomState[cardId].scale = 1.0;
    applyZoom(cardId);
  }

  // Mouse-wheel zoom on viewport
  document.addEventListener("wheel", e => {
    const vp = e.target.closest(".image-viewport");
    if (!vp) return;
    e.preventDefault();
    const cardId = vp.id.replace("viewport-", "");
    if (!zoomState[cardId]) return;
    const delta = e.deltaY < 0 ? 0.1 : -0.1;
    zoomState[cardId].scale = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, zoomState[cardId].scale + delta));
    applyZoom(cardId);
  }, { passive: false });

  function addMessage(role, text) {
    const msgs = document.getElementById("chatMessages");
    const div  = document.createElement("div");
    div.className = `message ${role}`;
    div.innerHTML = `
      <div class="message-avatar">${role === "ai" ? "✦" : "U"}</div>
      <div class="message-bubble">${escapeHtml(text)}</div>`;
    msgs.appendChild(div);
    msgs.scrollTop = msgs.scrollHeight;
    return div;
  }

  function addTyping() {
    const msgs = document.getElementById("chatMessages");
    const div  = document.createElement("div");
    div.className = "message ai";
    div.innerHTML = `
      <div class="message-avatar">✦</div>
      <div class="typing-indicator">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>`;
    msgs.appendChild(div);
    msgs.scrollTop = msgs.scrollHeight;
    return div;
  }

  function escapeHtml(str) {
    return String(str).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }
</script>
</body>
</html>
"""

# ══════════════════════════════════════════════════════════════════════════════
# FLASK
# ══════════════════════════════════════════════════════════════════════════════

app = Flask(__name__)
CORS(app)

_gemini_client = None

def get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/chat", methods=["POST"])
def chat():
    """
    Receives:
      { message, pieceType, styles[], material, occasion, stone }

    Builds a rich Gemini image prompt from all inputs,
    streams the Gemini response, extracts the first image,
    returns:
      { reply: "...", image_b64: "<base64 PNG>" }
    """
    body      = request.get_json(force=True) or {}
    message   = body.get("message", "").strip()
    piece     = body.get("pieceType", "ring")
    styles    = body.get("styles", ["Art Nouveau"])
    material  = body.get("material", "Sterling Silver")
    occasion  = body.get("occasion", "Everyday Wear")
    stone     = body.get("stone", "")

    if not message:
        return jsonify({"error": "message is required"}), 400

    style_str = ", ".join(styles) if styles else "elegant"
    stone_str = f", set with {stone}" if stone else ""

    # Rich, structured prompt fed to Gemini
    image_prompt = (
        "Generate a photorealistic luxury fine jewellery studio photograph. "
        "8K macro close-up on a dark velvet surface. "
        "Dramatic directional lighting that emphasises the metal texture and gemstone brilliance. "
        "No people, no text, no watermarks, no background clutter. "
        f"Piece type: {piece}. "
        f"Material: {material}{stone_str}. "
        f"Aesthetic style: {style_str}. "
        f"Occasion: {occasion}. "
        f"Design description: {message}."
    )

    try:
        client = get_gemini_client()

        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=image_prompt)],
            )
        ]

        config = types.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
        )

        image_b64  = None
        text_reply = None

        for chunk in client.models.generate_content_stream(
            model    = GEMINI_MODEL,
            contents = contents,
            config   = config,
        ):
            if not chunk.parts:
                continue
            for part in chunk.parts:
                # Capture first image chunk
                if image_b64 is None and part.inline_data and part.inline_data.data:
                    raw = part.inline_data.data
                    if isinstance(raw, (bytes, bytearray)):
                        image_b64 = base64.b64encode(raw).decode("utf-8")
                    else:
                        image_b64 = raw   # already b64 string in some SDK versions
                # Capture any text Gemini returns alongside the image
                if hasattr(part, "text") and part.text:
                    text_reply = (text_reply or "") + part.text

        if not image_b64:
            return jsonify({"error": "Gemini returned no image. Try rephrasing your description."}), 502

        reply_msg = (
            text_reply.strip()
            if text_reply
            else f"Here is your {style_str} {piece} in {material} ✦"
        )

        return jsonify({"reply": reply_msg, "image_b64": image_b64})

    except Exception as exc:
        app.logger.error("Gemini error: %s", exc)
        return jsonify({"error": str(exc)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  Evia AI — Milan AI Week Hackathon")
    print("  http://localhost:5000")
    print(f"  Gemini model : {GEMINI_MODEL}")
    print(f"  Gemini key   : {'set ✓' if GEMINI_API_KEY else 'MISSING ✗'}")
    print("=" * 55)
    app.run(debug=True, port=5000)