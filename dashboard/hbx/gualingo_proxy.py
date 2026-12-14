"""Included before the Gualingo SPA's catch-all route."""

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import RedirectResponse


router = APIRouter()
UPSTREAM = httpx.URL("http://127.0.0.1:8516")


@router.get("/hbx", include_in_schema=False)
def hbx_redirect():
    return RedirectResponse("/hbx/", status_code=308)


@router.api_route("/hbx/{path:path}", methods=["GET", "POST", "HEAD"], include_in_schema=False)
async def hbx_proxy(request: Request):
    body = bytearray()
    if request.method == "POST":
        async for chunk in request.stream():
            if len(body) + len(chunk) > 2048:
                return Response(status_code=413)
            body.extend(chunk)
    headers = {key: request.headers[key] for key in ("content-type", "origin", "cookie") if key in request.headers}
    try:
        async with httpx.AsyncClient(timeout=65, trust_env=False) as client:
            upstream = await client.request(request.method, UPSTREAM.copy_with(path=request.url.path),
                                            headers=headers, content=bytes(body))
    except httpx.RequestError:
        return Response("HBX 服务暂时不可用", status_code=502, media_type="text/plain")
    response = Response(upstream.content, status_code=upstream.status_code)
    for key, value in upstream.headers.multi_items():
        if key in {"content-type", "cache-control", "set-cookie", "allow", "location"}:
            response.headers.append(key, value)
    return response
