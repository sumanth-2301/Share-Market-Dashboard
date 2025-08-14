# backend.py
import os
import time
import asyncio
import json
from typing import Dict, List, Set, Any, Optional

import yfinance as yf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import aiohttp
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()  # optional .env for NEWSAPI_KEY

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", None)
POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", 5))  # seconds between polls for price updates
DEFAULT_HEATMAP_SYMBOLS = os.getenv("DEFAULT_HEATMAP_SYMBOLS", "AAPL MSFT GOOGL AMZN TSLA NVDA").split()

app = FastAPI(title="Real-Time Stock Backend")

# Allow local dev origins (change in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyser = SentimentIntensityAnalyzer()

# --- In-memory subscription manager for WebSocket clients ---
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[WebSocket, Set[str]] = {}
        # Map symbol to set of WebSockets (for quick broadcast)
        self.symbol_subscribers: Dict[str, Set[WebSocket]] = {}

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[websocket] = set()

    def disconnect(self, websocket: WebSocket):
        symbols = self.active_connections.pop(websocket, set())
        for s in symbols:
            subs = self.symbol_subscribers.get(s)
            if subs:
                subs.discard(websocket)
                if not subs:
                    self.symbol_subscribers.pop(s, None)

    async def subscribe(self, websocket: WebSocket, symbols: List[str]):
        current = self.active_connections.get(websocket, set())
        for s in symbols:
            s = s.upper()
            current.add(s)
            self.symbol_subscribers.setdefault(s, set()).add(websocket)
        self.active_connections[websocket] = current

    async def unsubscribe(self, websocket: WebSocket, symbols: List[str]):
        current = self.active_connections.get(websocket, set())
        for s in symbols:
            s = s.upper()
            current.discard(s)
            subs = self.symbol_subscribers.get(s)
            if subs:
                subs.discard(websocket)
                if not subs:
                    self.symbol_subscribers.pop(s, None)
        self.active_connections[websocket] = current

    def subscribers_for(self, symbol: str) -> Set[WebSocket]:
        return self.symbol_subscribers.get(symbol.upper(), set())

    async def broadcast(self, symbol: str, message: Dict[str, Any]):
        subs = list(self.subscribers_for(symbol))
        if not subs:
            return
        payload = json.dumps(message)
        for ws in subs:
            try:
                await ws.send_text(payload)
            except Exception:
                # ignoring failed sends; disconnect logic handled elsewhere
                pass

manager = ConnectionManager()

# --- Utility functions ---
def guess_domain_from_symbol(symbol: str) -> Optional[str]:
    """
    A naive mapping attempt to propose a domain for Clearbit logo lookup.
    Many tickers won't map 1:1 to a domain — we fall back to placeholder.
    """
    s = symbol.lower()
    # common mapping for well-known tickers:
    mapping = {
        "aapl": "apple.com",
        "msft": "microsoft.com",
        "googl": "abc.xyz",  # Google parent
        "goog": "abc.xyz",
        "amzn": "amazon.com",
        "tsla": "tesla.com",
        "nvda": "nvidia.com",
        "fb": "meta.com",
        "meta": "meta.com",
        "pypl": "paypal.com",
        "intc": "intel.com",
    }
    return mapping.get(s)

def get_stock_logo(symbol: str) -> str:
    """
    Return a logo URL. Prefer Clearbit for a domain guess, otherwise placeholder.
    """
    domain = guess_domain_from_symbol(symbol)
    if domain:
        return f"https://logo.clearbit.com/{domain}"
    # fallback: try Clearbit with symbol.com (may fail but ok)
    return f"https://logo.clearbit.com/{symbol.lower()}.com"

def format_price_info(ticker: yf.Ticker, short_symbol: str):
    """
    Returns dict with price, change, changePercent, name, logo
    """
    info = {}
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    name = info.get("shortName") or info.get("longName") or short_symbol
    # Use history to get recent close price
    try:
        hist = ticker.history(period="2d", interval="1m")
    except Exception:
        hist = None

    if hist is None or getattr(hist, "empty", True):
        # fallback to fast info
        price = info.get("regularMarketPrice") or info.get("previousClose") or 0.0
        prev = info.get("previousClose") or price
    else:
        try:
            price = float(hist["Close"].iloc[-1])
            prev = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else float(price)
        except Exception:
            price = info.get("regularMarketPrice") or info.get("previousClose") or 0.0
            prev = info.get("previousClose") or price

    change = price - prev
    change_percent = (change / prev * 100) if prev != 0 else 0.0
    return {
        "symbol": short_symbol.upper(),
        "price": round(price, 4),
        "change": round(change, 4),
        "changePercent": round(change_percent, 4),
        "name": name,
        "logo": get_stock_logo(short_symbol)
    }

async def get_stock_price(symbol: str):
    """
    Uses yfinance to get live-ish price info. Runs in thread to avoid blocking.
    """
    symbol = symbol.upper()
    def _sync():
        t = yf.Ticker(symbol)
        return format_price_info(t, symbol)
    result = await asyncio.to_thread(_sync)
    return result

async def get_stock_history(symbol: str, timeframe: str):
    """
    timeframe options: 1d,1wk,1mo,3mo,6mo,1y
    maps to yfinance period & interval choices for reasonable plotting
    returns dict: dates, open, high, low, close arrays
    """
    symbol = symbol.upper()
    tf_map = {
        "1d": ("1d", "1m"),
        "1wk": ("7d", "5m"),
        "1mo": ("1mo", "15m"),
        "3mo": ("3mo", "1h"),
        "6mo": ("6mo", "1d"),
        "1y": ("1y", "1d"),
    }
    period, interval = tf_map.get(timeframe, ("1mo", "15m"))
    def _sync():
        t = yf.Ticker(symbol)
        hist = t.history(period=period, interval=interval)
        if hist.empty:
            return {"error": "No historical data available for symbol"}
        # convert to simple lists
        dates = [d.isoformat() for d in hist.index.to_pydatetime().tolist()]
        return {
            "dates": dates,
            "open": [float(x) for x in hist["Open"].tolist()],
            "high": [float(x) for x in hist["High"].tolist()],
            "low": [float(x) for x in hist["Low"].tolist()],
            "close": [float(x) for x in hist["Close"].tolist()],
        }
    return await asyncio.to_thread(_sync)

# --- FastAPI endpoints ---
@app.get("/stock/{symbol}")
async def stock_info(symbol: str):
    """
    Return current price + simple metadata for a symbol.
    Response includes: symbol, price, change, changePercent, name, logo
    """
    try:
        info = await get_stock_price(symbol)
        return JSONResponse(content=info)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/stock/{symbol}/history")
async def stock_history(symbol: str, timeframe: str = Query("1mo")):
    """
    Provide historical OHLC arrays suitable for Plotly candlestick.
    timeframe: 1d,1wk,1mo,3mo,6mo,1y
    """
    try:
        hist = await get_stock_history(symbol, timeframe)
        if "error" in hist:
            return JSONResponse(content=hist, status_code=404)
        return JSONResponse(content=hist)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# News model
class NewsItem(BaseModel):
    title: str
    source: str
    url: str
    published_at: str
    summary: str = ""
    sentiment: str = "neutral"
    sentiment_score: float = 0.0

async def fetch_news_from_newsapi(query: str = "stock market", page_size: int = 10) -> List[NewsItem]:
    """
    Uses NewsAPI.org (if NEWSAPI_KEY set) to fetch headlines.
    If no key provided, fallback to returning an empty list (handled by caller).
    """
    if not NEWSAPI_KEY:
        return []
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "pageSize": page_size,
        "sortBy": "publishedAt",
        "language": "en",
        "apiKey": NEWSAPI_KEY,
    }
    async with aiohttp.ClientSession() as session:
        async with session.get(url, params=params, timeout=15) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
    items = []
    for a in data.get("articles", []):
        title = a.get("title") or ""
        url_ = a.get("url") or ""
        src = (a.get("source") or {}).get("name", "")
        published = a.get("publishedAt") or ""
        summary = (a.get("description") or "")[:300]
        vs = analyser.polarity_scores(title + ". " + summary)
        compound = vs.get("compound", 0.0)
        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"
        items.append(NewsItem(
            title=title,
            source=src,
            url=url_,
            published_at=published,
            summary=summary,
            sentiment=label,
            sentiment_score=compound
        ))
    return items

@app.get("/news")
async def news_endpoint(q: str = "stock market", limit: int = 10):
    """
    Get recent market news with sentiment.
    If NEWSAPI_KEY is not provided, returns mock sample news (so frontend still works).
    """
    try:
        items = await fetch_news_from_newsapi(query=q, page_size=limit)
        if not items:
            # Fallback sample news if no API key or fetch failed
            sample = [
                {
                    "title": "Global markets rally as earnings beat expectations",
                    "source": "Example News",
                    "url": "",
                    "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "summary": "Stocks rose after several companies reported stronger-than-expected profits.",
                    "sentiment": "positive",
                    "sentiment_score": 0.6
                },
                {
                    "title": "Supply-chain worries push some stocks lower",
                    "source": "Example News",
                    "url": "",
                    "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "summary": "Concerns about supply constraints are weighing on manufacturing firms.",
                    "sentiment": "negative",
                    "sentiment_score": -0.45
                }
            ]
            return JSONResponse(content=sample)
        # Convert pydantic models to dicts
        return JSONResponse(content=[item.dict() for item in items])
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Market heatmap endpoint (optional) ---
@app.get("/market/heatmap")
async def market_heatmap(limit: int = 9):
    """
    Return a simple heatmap data structure: top symbols with changePercent.
    Priority:
      1. Use currently subscribed symbols (manager.symbol_subscribers keys)
      2. Else use DEFAULT_HEATMAP_SYMBOLS env list
    Returns: {"items": [{"symbol": "AAPL", "changePercent": 1.23}, ...]}
    """
    try:
        symbols = list(manager.symbol_subscribers.keys())
        if not symbols:
            symbols = DEFAULT_HEATMAP_SYMBOLS

        # limit to some number (we will trim to nearest grid)
        symbols = symbols[:50]  # cap for performance
        tasks = [get_stock_price(s) for s in symbols]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        items = []
        for res in results:
            if isinstance(res, Exception):
                continue
            items.append({
                "symbol": res.get("symbol"),
                "changePercent": res.get("changePercent", 0.0),
                "price": res.get("price", 0.0),
                "name": res.get("name", "")
            })

        # sort by absolute change % and pick top movers
        items_sorted = sorted(items, key=lambda x: abs(x.get("changePercent", 0.0)), reverse=True)[:limit]
        return JSONResponse(content={"items": items_sorted})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Background polling task for live prices ---
async def price_poller():
    while True:
        try:
            symbols = list(manager.symbol_subscribers.keys())
            if symbols:
                # batch process — yfinance supports multiple tickers separated by space
                # fetch individually to be safe
                tasks = [get_stock_price(s) for s in symbols]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for i, res in enumerate(results):
                    if isinstance(res, Exception):
                        continue
                    symbol = res.get("symbol")
                    message = {"type": "price_update",
                               "symbol": symbol,
                               "price": res.get("price"),
                               "change": res.get("change"),
                               "changePercent": res.get("changePercent")}
                    # broadcast to subscribers of this symbol
                    await manager.broadcast(symbol, message)
            await asyncio.sleep(POLL_INTERVAL)
        except Exception:
            # avoid crashing the loop; sleep and continue
            await asyncio.sleep(POLL_INTERVAL)

# Start background task on startup
@app.on_event("startup")
async def startup_event():
    loop = asyncio.get_event_loop()
    loop.create_task(price_poller())

# --- WebSocket endpoint ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket expects JSON messages:
    {"type": "subscribe", "symbols": ["AAPL","MSFT"]}
    {"type": "unsubscribe", "symbols": ["AAPL"]}
    """
    await manager.connect(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                payload = json.loads(raw)
            except Exception:
                await websocket.send_text(json.dumps({"error": "invalid json"}))
                continue

            msg_type = payload.get("type")
            if msg_type == "subscribe":
                syms = payload.get("symbols", [])
                await manager.subscribe(websocket, syms)
                await websocket.send_text(json.dumps({"type": "subscribed", "symbols": list(manager.active_connections[websocket])}))
            elif msg_type == "unsubscribe":
                syms = payload.get("symbols", [])
                await manager.unsubscribe(websocket, syms)
                await websocket.send_text(json.dumps({"type": "unsubscribed", "symbols": list(manager.active_connections[websocket])}))
            elif msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
            else:
                await websocket.send_text(json.dumps({"error": "unknown message type"}))
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        # Ensure disconnection cleanup
        manager.disconnect(websocket)
