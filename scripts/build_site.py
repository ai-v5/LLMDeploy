"""Build allowlisted public documents and the fixed landing template."""
import argparse
import html
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import unicodedata
from urllib.parse import quote, unquote, urlsplit
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
HOME_SOURCES = {'index.html': 'site/home.html', 'en/index.html': 'site/home.en.html'}
LABELS = {
    'zh-CN': {
        'catalog': '部署文档', 'index': '文档目录', 'skip': '跳到正文',
        'locale': '语言', 'source': '查看 Markdown 源文件',
        'license': '原创内容采用 AGPL-3.0-only，上游保留原许可。',
        'settings': '统计设置', 'privacy': 'Google 隐私权政策',
        'consent': '经您允许，本站使用 Google Analytics 统计页面访问和互动，可能使用 Cookie 并处理页面地址、设备信息与近似地区。拒绝后不加载统计代码。',
        'change': '可随时通过“统计设置”更改选择。',
        'storage': '浏览器未能保存您的选择。本页已停止统计；请检查浏览器存储设置，清除此网站的本地存储，并关闭其他已打开的站点标签页后重新选择。',
        'accept': '允许统计', 'reject': '拒绝统计',
    },
    'en': {
        'catalog': 'Deployment guides', 'index': 'Documentation', 'skip': 'Skip to content',
        'locale': 'Language', 'source': 'View Markdown source',
        'license': 'Original content is AGPL-3.0-only. Upstream licenses still apply.',
        'settings': 'Analytics settings', 'privacy': 'Google Privacy Policy',
        'consent': 'With your permission, Google Analytics measures page visits and interactions. It may use cookies and process page URLs, device information, and approximate location. Declining keeps analytics disabled.',
        'change': 'You can change your choice in Analytics settings.',
        'storage': 'Your browser could not save your choice. Analytics are disabled on this page. Check your browser storage settings, clear this site’s local storage, close other open tabs for this site, and try again.',
        'accept': 'Allow analytics', 'reject': 'Decline analytics',
    },
}


def slug(value, separator):
    value = ''.join(c for c in html.unescape(value).lower()
                    if c in '-_ ' or unicodedata.category(c)[0] in 'LN')
    return re.sub(r'\s', separator, value)


def localized_pages(config):
    for page in config['pages']:
        if page['output'].startswith('en/'):
            raise ValueError('RESERVED_LOCALE_PATH')
        translation = page.get('en')
        if not isinstance(translation, dict) or set(translation) != {'source', 'title', 'description'}:
            raise ValueError('INVALID_ENGLISH_TRANSLATION')
        yield {**page, 'lang': 'zh-CN', 'alternate': 'en/' + page['output']}
        yield {**page, **translation, 'lang': 'en', 'output': 'en/' + page['output'], 'alternate': page['output']}


def canonical_url(config, output):
    if output in HOME_SOURCES:
        output = output.removesuffix('index.html')
    return config['url'] + output


def pages(config):
    sources, outputs = set(), set()
    mapping = {}
    for page in localized_pages(config):
        source, output = page['source'], page['output']
        for value in (source, output):
            path = PurePosixPath(value)
            if path.is_absolute() or '..' in path.parts or '\\' in value or any(p.startswith('.') for p in path.parts):
                raise ValueError('INVALID_SITE_PATH')
        landing = source == HOME_SOURCES.get(output)
        if not landing and source not in ('README.md', 'THIRD_PARTY_NOTICES.md') and not source.startswith('docs/'):
            raise ValueError('SOURCE_OUTSIDE_PUBLIC_DOCUMENTATION')
        if (not landing and not source.endswith('.md')) or not output.endswith('.html') or source in sources or output in outputs:
            raise ValueError('DUPLICATE_OR_INVALID_PAGE')
        if (output in HOME_SOURCES) != landing:
            raise ValueError('INVALID_HOME_TEMPLATE')
        sources.add(source)
        outputs.add(output)
        mapping[source] = output
    return mapping


class Links(HTMLParser):
    def __init__(self, source, config, mapping, root):
        super().__init__(convert_charrefs=False)
        self.source, self.config, self.mapping, self.root = source, config, mapping, root
        self.result = []

    def rewrite(self, value):
        url = urlsplit(value)
        if url.scheme or url.netloc or not url.path:
            return value
        path = posixpath.normpath(posixpath.join(posixpath.dirname(self.source), unquote(url.path)))
        if path.startswith('../') or path.startswith('/'):
            raise ValueError('DOCUMENT_LINK_OUTSIDE_REPOSITORY')
        target = self.root / path
        if not target.exists():
            raise ValueError('BROKEN_DOCUMENT_LINK:' + self.source + ':' + path)
        if path in self.mapping:
            result = canonical_url(self.config, self.mapping[path])
        else:
            kind = 'tree' if target.is_dir() else 'blob'
            result = self.config['repository'] + '/' + kind + '/' + self.config['branch'] + '/' + quote(path)
        return result + ('?' + url.query if url.query else '') + ('#' + url.fragment if url.fragment else '')

    def handle_starttag(self, tag, attrs):
        self.result.append('<' + tag + ''.join(' ' + key + ('="' + html.escape(self.rewrite(value) if key in ('href', 'src') else value, quote=True) + '"' if value is not None else '') for key, value in attrs) + '>')

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.result[-1] = self.result[-1][:-1] + ' />'

    def handle_endtag(self, tag):
        self.result.append('</' + tag + '>')

    def handle_data(self, data):
        self.result.append(data)

    def handle_entityref(self, name):
        self.result.append('&' + name + ';')

    def handle_charref(self, name):
        self.result.append('&#' + name + ';')

    def handle_comment(self, data):
        self.result.append('<!--' + data + '-->')


def verification_files(config, root):
    files = {}
    for name in config.get('google_verification_files', []):
        if not re.fullmatch(r'google[0-9a-f]{16}\.html', name) or name in files:
            raise ValueError('INVALID_GOOGLE_VERIFICATION_FILE')
        raw = (root / 'site/verification' / name).read_bytes()
        if raw.rstrip(b'\r\n') != ('google-site-verification: ' + name).encode('ascii'):
            raise ValueError('INVALID_GOOGLE_VERIFICATION_CONTENT')
        files[name] = raw
    return files


def render_page(page, config, entries, content, verification):
    lang = page['lang']
    labels = LABELS[lang]
    repository = config['repository']
    prefix = 'en/' if lang == 'en' else ''
    home = canonical_url(config, prefix + 'index.html')
    catalog = canonical_url(config, prefix + 'deployments.html')
    canonical = canonical_url(config, page['output'])
    alternate = canonical_url(config, page['alternate'])
    zh_url, en_url = (alternate, canonical) if lang == 'en' else (canonical, alternate)
    landing = page['output'] in HOME_SOURCES

    def language_link(code, name, url):
        active = ' aria-current="page"' if lang == code else ''
        return f'<a href="{url}" lang="{code}" hreflang="{code}"{active}>{name}</a>'

    def navigation_link(item):
        active = ' aria-current="page"' if page['output'] == item['output'] else ''
        return f'<a href="{canonical_url(config, item["output"])}"{active}>{html.escape(item["title"])}</a>'

    header = f'''<header class="site-header"><div class="header-inner">
<a class="brand" href="{home}"><span class="brand-mark" aria-hidden="true"></span>LLMDeploy</a>
<div class="header-controls"><a class="catalog-link" href="{catalog}">{labels['catalog']}</a>
<a class="github-link" href="{repository}">GitHub <span aria-hidden="true">↗</span></a>
<nav class="language-switch" aria-label="{labels['locale']}">
{language_link('zh-CN', '中文', zh_url)}{language_link('en', 'English', en_url)}
</nav></div></div></header>'''
    if not landing:
        source_url = f"{repository}/blob/{config['branch']}/{quote(page['source'])}"
        article = f'<main class="guide" id="content">{content}<div class="document-source"><a href="{source_url}">{labels["source"]} ↗</a></div></main>'
        if page.get('layout') == 'article':
            content = f'<div class="standalone">{article}</div>'
        else:
            nav = ''.join(navigation_link(item) for item in entries
                          if item['lang'] == lang and item['output'] not in HOME_SOURCES)
            content = f'''<div class="layout">
<aside class="desktop-nav"><nav aria-label="{labels['index']}"><p>{labels['index']}</p>{nav}</nav></aside>
<details class="mobile-nav"><summary>{labels['index']}</summary><nav aria-label="{labels['index']}">{nav}</nav></details>
{article}</div>'''

    assets = posixpath.relpath('assets', posixpath.dirname(page['output']) or '.')
    home_style = f'<link rel="stylesheet" href="{assets}/home.css">' if landing else ''
    meta = f'<meta name="google-site-verification" content="{verification}">' if verification else ''
    title, description = (html.escape(page[key], quote=True) for key in ('title', 'description'))
    og_locale = 'en_US' if lang == 'en' else 'zh_CN'
    privacy_separator = '. ' if lang == 'en' else '。'
    notices = canonical_url(config, prefix + 'third-party.html')
    return f'''<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><meta name="description" content="{description}">
<link rel="canonical" href="{canonical}">
<link rel="alternate" hreflang="zh-CN" href="{zh_url}"><link rel="alternate" hreflang="en" href="{en_url}"><link rel="alternate" hreflang="x-default" href="{zh_url}">
<meta property="og:type" content="website"><meta property="og:locale" content="{og_locale}">
<meta property="og:title" content="{title}"><meta property="og:url" content="{canonical}"><meta property="og:description" content="{description}">{meta}
<link rel="stylesheet" href="{assets}/style.css">{home_style}
<link rel="sitemap" type="application/xml" href="{config['url']}sitemap.xml"><script src="{assets}/analytics.js" defer></script></head>
<body class="{'landing' if landing else 'document'}"><a class="skip" href="#content">{labels['skip']}</a>
{header}{content}
<footer class="site-footer"><div><a class="footer-brand" href="{home}">LLMDeploy</a>
<a href="{notices}">{labels['license']}</a><a href="{repository}">GitHub</a><button type="button" id="analytics-settings">{labels['settings']}</button></div></footer>
<div id="analytics-consent" role="region" aria-label="{labels['settings']}" hidden><div class="consent-inner"><p>{labels['consent']} <a href="https://policies.google.com/privacy">{labels['privacy']}</a>{privacy_separator}{labels['change']}</p><p id="analytics-storage-warning" hidden>{labels['storage']}</p><div class="consent-actions"><button type="button" id="analytics-accept">{labels['accept']}</button><button type="button" id="analytics-reject">{labels['reject']}</button></div></div></div>
</body></html>
'''




def build(output, root=ROOT):
    import markdown
    config = json.loads((root / 'site/config.json').read_text(encoding='utf-8'))
    mapping = pages(config)
    verification_assets = verification_files(config, root)
    # Require a new directory so no stale files or private inputs survive.
    output.mkdir(parents=True, exist_ok=False)
    (output / 'assets').mkdir()
    for asset in ('style.css', 'home.css', 'analytics.js'):
        (output / 'assets' / asset).write_bytes((root / 'site' / asset).read_bytes())
    for name, raw in verification_assets.items():
        (output / name).write_bytes(raw)
    verification = config.get('google_site_verification', '')
    if verification and not re.fullmatch(r'[A-Za-z0-9_-]+', verification):
        raise ValueError('INVALID_GOOGLE_VERIFICATION_TAG')
    entries = list(localized_pages(config))
    for page in entries:
        body = (root / page['source']).read_text(encoding='utf-8')
        if page['output'] not in HOME_SOURCES:
            md = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc'], extension_configs={'toc': {'slugify': slug}})
            body = md.convert(body)
        links = Links(page['source'], config, mapping, root)
        links.feed(body)
        links.close()
        document = render_page(page, config, entries, ''.join(links.result), verification)
        path = output / page['output']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document, encoding='utf-8', newline='\n')
    namespace = 'http://www.sitemaps.org/schemas/sitemap/0.9'
    ET.register_namespace('', namespace)
    sitemap = ET.Element('{' + namespace + '}urlset')
    for page in entries:
        url = ET.SubElement(sitemap, '{' + namespace + '}url')
        ET.SubElement(url, '{' + namespace + '}loc').text = canonical_url(config, page['output'])
    ET.ElementTree(sitemap).write(output / 'sitemap.xml', encoding='utf-8', xml_declaration=True)
    (output / 'robots.txt').write_text('User-agent: *\nAllow: /\nSitemap: ' + config['url'] + 'sitemap.xml\n', encoding='utf-8')
    (output / '.nojekyll').write_text('', encoding='utf-8')
    return len(mapping)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print('PUBLIC_PAGES_BUILT:', build(parser.parse_args().output))
