import importlib.util
import json
from html.parser import HTMLParser
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from scripts.build_site import ROOT, Links, build, pages, slug, verification_files


OPERATOR_MEDIA = {
    lang: tuple(f'ascend-950-{operator}{suffix}' for operator in ('megamoe', 'fa', 'dsa'))
    for lang, suffix in (('zh-CN', ''), ('en', '.en'))
}


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.links, self.ids, self.meta, self.scripts = [], set(), {}, []
        self.anchor_links = []
        self.deployment_tabs = {}
        self.videos, self.video_sources = [], []
        self.video_progress = []
        self.chapter_times = []
        self.operator_views = {}
        self.section_parents = {}
        self.containers = []
        self.lang, self.canonical, self.alternates, self.language_links = None, None, {}, {}
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section' and 'aria-labelledby' in attrs:
            self.section_parents[attrs['aria-labelledby']] = next(
                (element_id for element_id in reversed(self.containers) if element_id), None)
        if tag in ('section', 'div'):
            self.containers.append(attrs.get('id'))
        if tag == 'html':
            self.lang = attrs.get('lang')
        if tag == 'link' and attrs.get('rel') == 'canonical':
            self.canonical = attrs['href']
        if tag == 'link' and attrs.get('rel') == 'alternate':
            self.alternates[attrs['hreflang']] = attrs['href']
        if tag == 'a' and 'hreflang' in attrs:
            self.language_links[attrs['hreflang']] = (attrs['href'], attrs.get('aria-current'))
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        if 'href' in attrs:
            self.links.append(attrs['href'])
            if tag == 'a':
                self.anchor_links.append(attrs['href'])
                if attrs.get('id', '').startswith('tab-'):
                    self.deployment_tabs[attrs['id'][4:]] = (attrs['href'], attrs.get('aria-current'))
        if tag == 'script' and 'src' in attrs:
            self.scripts.append(attrs['src'])
        if tag == 'video':
            self.videos.append(attrs)
        if tag == 'source' and attrs.get('type') == 'video/mp4':
            self.video_sources.append(attrs['src'])
        if tag == 'input' and 'data-video-progress' in attrs:
            self.video_progress.append(attrs)
        if tag == 'button' and 'data-seek' in attrs:
            self.chapter_times.append((attrs['data-seek'], attrs.get('aria-current')))
        if tag == 'input' and attrs.get('name') == 'operator-view':
            self.operator_views[attrs['id']] = 'checked' in attrs
        if tag == 'meta' and 'name' in attrs:
            self.meta[attrs['name']] = attrs.get('content')

    def handle_endtag(self, tag):
        if tag in ('section', 'div') and self.containers:
            self.containers.pop()


class SiteTests(unittest.TestCase):
    def test_reject_private_and_duplicate_publish_inputs(self):
        def entry(source, output, english='docs/en/guide.md'):
            return {'source': source, 'output': output,
                    'en': {'source': english, 'title': 'Guide', 'description': 'Deployment guide'}}

        invalid = [
            entry('local/receipt.md', 'receipt.html'), entry('../README.md', 'guide.html'),
            entry('docs/../local/token.md', 'guide.html'), entry('README.md', '../guide.html'),
            entry('README.md', 'guide.html', 'local/receipt.md'),
            entry('README.md', 'guide.html', 'docs/en/../../local/token.md'),
            entry('README.md', 'en/guide.html'),
            {'source': 'README.md', 'output': 'guide.html'},
        ]
        for page in invalid:
            with self.subTest(page=page), self.assertRaises(ValueError):
                pages({'pages': [page]})
        for first, second in [
            (entry('README.md', 'guide.html'), entry('docs/x.md', 'guide.html', 'docs/en/x.md')),
            (entry('README.md', 'guide.html'), entry('docs/x.md', 'other.html')),
        ]:
            with self.assertRaises(ValueError):
                pages({'pages': [first, second]})

    def test_future_platforms_are_not_advertised_as_validated(self):
        catalog = json.loads((ROOT / 'recipes/catalog.json').read_text(encoding='utf-8'))
        text = json.dumps(catalog)
        self.assertIn('planned-not-validated', text)
        self.assertIn('A2', text)
        self.assertIn('A3', text)

    def test_landing_template_is_allowed_only_as_the_homepage(self):
        home = {'source': 'site/home.html', 'output': 'index.html',
                'en': {'source': 'site/home.en.html', 'title': 'Home', 'description': 'LLMDeploy'}}
        self.assertEqual(pages({'pages': [home]}),
                         {'site/home.html': 'index.html', 'site/home.en.html': 'en/index.html'})
        for invalid in [
            {**home, 'source': 'site/other.html'}, {**home, 'source': 'README.md'},
            {**home, 'output': 'other.html'},
            {**home, 'en': {**home['en'], 'source': 'docs/en/guide.md'}},
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                pages({'pages': [invalid]})

    def test_public_templates_reject_references_to_private_local_assets(self):
        config = {'url': 'https://example.org/', 'repository': 'https://example.org/source', 'branch': 'main'}
        for attribute in ('href', 'src'):
            for target in ('../local/flow.js', '../%6cocal/flow.js'):
                with self.subTest(attribute=attribute, target=target), self.assertRaisesRegex(ValueError, 'PRIVATE_DOCUMENT_LINK'):
                    Links('site/home.html', config, {}, ROOT).feed(f'<a {attribute}="{target}"></a>')

    @unittest.skipUnless(importlib.util.find_spec('markdown'), 'Install site/requirements.txt for Pages verification')
    def test_landing_page_shows_core_deployments_without_documentation_chrome(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'site'
            build(output)
            text = (output / 'index.html').read_text(encoding='utf-8')
            self.assertIn('class="landing"', text)
            for unwanted in ['aria-label="文档目录"', 'document-source']:
                self.assertNotIn(unwanted, text)
            for topology in ['单机 8 卡', '单机 5 卡', 'TP1 / DP5 / EP5', '8P＋8D 分离', '16 卡 EP16 混部']:
                self.assertIn(topology, text)
            for model_or_engine in ['Qwen4-35B-A3B', 'DeepSeek-V4.1-Flash-1017', 'DeepInfer', 'vLLM Ascend', 'MiniMax-H3']:
                self.assertIn(model_or_engine, text)
            self.assertIn('双机在线 API 尚未验收', text)
            self.assertIn('五卡专家映射补丁', (output / 'a5/950dt/vllm-five-card.html').read_text(encoding='utf-8'))
            self.assertIn('https://ai-v5.github.io/LLMDeploy/a5/950dt/vllm-five-card.html', Document(text).links)
            english = (output / 'en/index.html').read_text(encoding='utf-8')
            self.assertIn('Routed W4A8', english)
            self.assertIn('Online API verification is pending', english)

    @unittest.skipUnless(importlib.util.find_spec('markdown'), 'Install site/requirements.txt for Pages verification')
    def test_site_contains_only_allowlisted_pages_with_valid_metadata_links_and_sitemap(self):
        config = json.loads((ROOT / 'site/config.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'site'
            self.assertEqual(build(output), 2 * len(config['pages']))
            names = {prefix + page['output'] for prefix in ('', 'en/') for page in config['pages']}
            documents = {name: Document((output / name).read_text(encoding='utf-8')) for name in names}
            def public_url(name):
                return config['url'] + (name.removesuffix('index.html') if name in ('index.html', 'en/index.html') else name)

            for page in config['pages']:
                zh, en = page['output'], 'en/' + page['output']
                expected_alternates = {'zh-CN': public_url(zh), 'en': public_url(en), 'x-default': public_url(zh)}
                for name, lang in ((zh, 'zh-CN'), (en, 'en')):
                    doc = documents[name]
                    self.assertEqual(doc.lang, lang)
                    self.assertEqual(doc.canonical, public_url(name))
                    self.assertEqual(doc.alternates, expected_alternates)
                    self.assertEqual(doc.language_links, {
                        key: (expected_alternates[key], 'page' if key == lang else None)
                        for key in ('zh-CN', 'en')
                    })
            for prefix in ('', 'en/'):
                guide_url = public_url(prefix + 'minimax-h3.html')
                self.assertIn(guide_url, documents[prefix + 'index.html'].links)
                for retired in ('deployments.html', 'new-platform.html', 'publishing.html'):
                    self.assertNotIn(prefix + retired, documents)
                for linked in ('migration.html', 'a5/950dt/deepinfer-topologies.html',
                               'a5/950dt/vllm-qwen4-w4a8-routed.html',
                               'a2/910b2/deepseek-v41-flash-1017.html'):
                    self.assertIn(public_url(prefix + linked), documents[prefix + 'index.html'].anchor_links)
                home = documents[prefix + 'index.html']
                self.assertTrue({'deployments', 'training', 'operators', 'operations'} <= home.ids)
                inference_sections = [section for section, parent in home.section_parents.items()
                                      if parent == 'deployments']
                self.assertEqual(inference_sections[-1], 'operations-title')
                self.assertEqual([section for section, parent in home.section_parents.items()
                                  if parent == 'operators'], ['architecture-title'])
                self.assertNotIn('#operations', home.anchor_links)
                self.assertEqual(home.deployment_tabs, {
                    'deployments': ('#deployments', 'location'),
                    'training': ('#training', None),
                    'operators': ('#operators', None),
                })
                self.assertIn(public_url(prefix + 'operators/ascend-950.html'), home.anchor_links)
                recipe = public_url(prefix + 'training/qwen4.html')
                for route in ('fp8-lora', 'mxfp4-sft', 'vq4-sft'):
                    self.assertIn(recipe + '#' + route, home.anchor_links)
                model_document = (output / (prefix + 'a5/950dt/vllm-qwen4-w4a8-routed.html')).read_text(encoding='utf-8')
                self.assertIn('W4A8_MXFP routed expert selected', model_document)
                self.assertIn('--runtime=ascend', model_document)
            assets = {'style.css', 'home.css', 'home.js', 'analytics.js', 'operator-video.js',
                      *(stem + extension for locale in OPERATOR_MEDIA.values() for stem in locale
                        for extension in ('.mp4', '.webp', '.gif'))}
            expected = (set(documents) | {'assets/' + asset for asset in assets}
                        | {'sitemap.xml', 'robots.txt', '.nojekyll'} | set(config.get('google_verification_files', [])))
            self.assertEqual({p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}, expected)
            categories = {page['output']: page.get('category', 'deployments') for page in config['pages']}
            for name, document in documents.items():
                landing = name in ('index.html', 'en/index.html')
                relative_name = name.removeprefix('en/')
                architecture = relative_name == 'operators/ascend-950.html'
                rendered = (output / name).read_text(encoding='utf-8')
                footer = rendered.split('<footer', 1)[1].split('</footer>', 1)[0]
                notice = ('Disclaimer</strong> The information and materials on this site are publicly available'
                          if document.lang == 'en' else '免责声明</strong> 本站展示的信息和资料均可通过外部公开渠道获取')
                self.assertIn('id="site-disclaimer"', footer)
                self.assertIn(notice, footer)
                if not landing:
                    self.assertNotIn('desktop-nav', rendered)
                    self.assertNotIn('mobile-nav', rendered)
                    locale_home = public_url('en/index.html' if name.startswith('en/') else 'index.html')
                    self.assertEqual(document.deployment_tabs, {
                        anchor: (locale_home + '#' + anchor, 'location' if categories[relative_name] == anchor else None)
                        for anchor in ('deployments', 'training', 'operators')
                    })
                    allowed = {locale_home, *document.alternates.values()}
                    for link in document.anchor_links:
                        if link.startswith(config['url']):
                            self.assertIn(link.split('#', 1)[0].split('?', 1)[0], allowed, (name, link))
                self.assertTrue({'analytics-consent', 'analytics-accept', 'analytics-reject', 'analytics-settings', 'analytics-storage-warning'} <= document.ids)
                scripts = {'analytics.js'}
                if landing:
                    scripts.add('home.js')
                if landing or architecture:
                    scripts.add('operator-video.js')
                    stems = OPERATOR_MEDIA[document.lang]
                    for field, extension in (
                            (document.video_sources, '.mp4'), ([video['poster'] for video in document.videos], '.webp')):
                        expected_media = {(output / 'assets' / (stem + extension)).resolve() for stem in stems}
                        actual_media = {(output / name).parent.joinpath(src).resolve() for src in field}
                        self.assertEqual(actual_media, expected_media)
                    self.assertEqual(len(document.videos), 3)
                    for video in document.videos:
                        self.assertTrue({'controls', 'playsinline', 'muted'} <= video.keys())
                        self.assertEqual(video['preload'], 'none')
                        self.assertNotIn('autoplay', video)
                    self.assertEqual(len(document.video_progress), 3)
                    for progress in document.video_progress:
                        self.assertEqual(progress['type'], 'range')
                        self.assertTrue(progress['aria-label'])
                        self.assertIn('disabled', progress)
                    expected_chapters = [(f'{index * 3.2:.1f}', 'step' if index == 0 else None)
                                         for count in (7, 6, 7) for index in range(count)]
                    self.assertEqual(document.chapter_times, expected_chapters)
                    self.assertEqual(document.operator_views, {
                        'show-megamoe': True, 'show-fa': False, 'show-dsa': False,
                    })
                    self.assertTrue({'figure-megamoe', 'figure-fa', 'figure-dsa'} <= document.ids)
                self.assertEqual(
                    {(output / name).parent.joinpath(script).resolve() for script in document.scripts},
                    {(output / 'assets' / script).resolve() for script in scripts},
                )
                self.assertEqual(len(document.scripts), len(scripts))
                self.assertTrue(document.meta['description'])
                self.assertNotIn('google-site-verification', document.meta)
                for link in document.links:
                    if not link.startswith(config['url']) and not link.startswith('#'):
                        continue
                    relative = link[len(config['url']):] if link.startswith(config['url']) else name + link
                    url = urlsplit(relative)
                    target = unquote(url.path)
                    if not target or target.endswith('/'):
                        target += 'index.html'
                    self.assertTrue((output / target).is_file(), (name, link))
                    if url.fragment and target in documents:
                        self.assertIn(unquote(url.fragment), documents[target].ids, (name, link))
            urls = ET.parse(output / 'sitemap.xml').findall('{*}url/{*}loc')
            self.assertEqual(len(urls), len(documents))
            self.assertEqual({u.text for u in urls}, {public_url(name) for name in documents})
            with self.assertRaises(FileExistsError):
                build(output)

    @unittest.skipUnless(importlib.util.find_spec('markdown'), 'Install site/requirements.txt for Pages verification')
    def test_public_architecture_contains_only_the_public_renders(self):
        markers = ('data-ascend-950', 'data-chip-mode', 'data-active-paths',
                   'const programs =', 'chip-pulse', 'ascend-950-private', 'ascend-950.js', 'ascend-950.css')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'site'
            build(output)
            for locale in OPERATOR_MEDIA.values():
                for stem in locale:
                    for extension in ('.mp4', '.webp', '.gif'):
                        name = stem + extension
                        asset = (output / 'assets' / name).read_bytes()
                        self.assertEqual(asset, (ROOT / 'site' / name).read_bytes())
                        if extension == '.mp4':
                            self.assertEqual(asset[4:8], b'ftyp')
                            self.assertGreater(asset.find(b'moov'), 0)
                            self.assertLess(asset.find(b'moov'), asset.find(b'mdat'))
                        elif extension == '.webp':
                            self.assertEqual((asset[:4], asset[8:12]), (b'RIFF', b'WEBP'))
                        else:
                            self.assertEqual(asset[:6], b'GIF89a')
            for path in output.rglob('*'):
                if path.suffix in {'.html', '.js', '.css', '.json', '.svg'}:
                    text = path.read_text(encoding='utf-8')
                    for marker in markers:
                        self.assertNotIn(marker, text, path.relative_to(output))

    def test_unicode_anchors(self):
        self.assertEqual(slug('DeepInfer 共享机器让机恢复', '-'), 'deepinfer-共享机器让机恢复')

    def test_verification_cannot_publish_other_files_or_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('../README.md', '/private/key.html', 'arbitrary.html'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    verification_files({'google_verification_files': [name]}, root)
            path = root / 'site/verification/googlef1de4c0e8dff2f1b.html'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'not a Google verification marker')
            with self.assertRaisesRegex(ValueError, 'INVALID_GOOGLE_VERIFICATION_CONTENT'):
                verification_files({'google_verification_files': [path.name]}, root)

    @unittest.skipUnless(importlib.util.find_spec('markdown'), 'Install site/requirements.txt for Pages verification')
    def test_google_verification_file_is_published_byte_for_byte(self):
        config = json.loads((ROOT / 'site/config.json').read_text(encoding='utf-8'))
        self.assertEqual(config['google_verification_files'], ['googlef1de4c0e8dff2f1b.html'])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'site'
            build(output)
            for name in config['google_verification_files']:
                self.assertEqual((output / name).read_bytes(), (ROOT / 'site/verification' / name).read_bytes())
                self.assertNotIn(name, (output / 'sitemap.xml').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
