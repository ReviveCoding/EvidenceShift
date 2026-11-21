"""Recollect the Firecrawl arm of the public benchmark when a fresh run is requested."""
import csv
import json
import os
import random
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from documents import CACHE, D, sha
from common import write_json


def fetch(doc, api_key):
    stem = CACHE / ('firecrawl_' + doc['doc'])
    if stem.with_suffix('.json').exists():
        return
    opts = {'url': doc['url'], 'formats': ['markdown'], 'onlyMainContent': True, 'maxAge': 0}
    req = Request('https://api.firecrawl.dev/v2/scrape', data=json.dumps(opts).encode(),
                  headers={'Authorization': 'Bearer ' + api_key, 'Content-Type': 'application/json'})
    start = time.monotonic()
    body, state, error, code, credits = '', 'error', None, None, None
    try:
        with urlopen(req, timeout=90) as response:
            code = response.status
            result = json.load(response)
        if result.get('success'):
            data = result['data']
            body = data.get('markdown') or ''
            state = 'ok'
            credits = (data.get('metadata') or {}).get('creditsUsed')
        else:
            error = 'provider_error'
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        code, error = getattr(exc, 'code', code), type(exc).__name__
    elapsed = time.monotonic() - start
    stem.with_suffix('.txt').write_text(body, encoding='utf-8')
    write_json(stem.with_suffix('.json'), dict(doc=doc['doc'], provider='firecrawl', status=state,
               http_status=code, latency_s=elapsed, credits=credits, error_type=error,
               sha256=sha(body), size=len(body.encode('utf-8'))))
    if code in (401, 402, 403, 429):
        raise SystemExit('Firecrawl returned HTTP %s. This live run stopped.' % code)


if __name__ == '__main__':
    key = os.environ.get('FIRECRAWL_API_KEY')
    if not key:
        raise SystemExit('Set FIRECRAWL_API_KEY to collect new responses.')
    with (D / 'manifest.csv').open(encoding='utf-8') as stream:
        docs = list(csv.DictReader(stream))
    random.Random(4971).shuffle(docs)
    for item in docs:
        fetch(item, key)
