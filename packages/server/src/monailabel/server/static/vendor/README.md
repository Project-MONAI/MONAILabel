# Vendored browser files

Unmodified upstream files, served from `/static/vendor/` so that no page loads code from another host. Formatting hooks skip them. The release check and the test suite compare these SHA-256 values.

| File | SHA-256 |
| --- | --- |
| `markdown-it-15.0.2.min.mjs` | `85feb50fd6ce1b7c49acb02b0337eb622ecc4fc2ed4ae0dcbb8c084556d463b6` |
| `swagger-ui-5.36.0/swagger-ui-bundle.js` | `b164c5a22535e40dae08c00271674a67e437ec195098c55fcedf8ffac7ac3c88` |
| `swagger-ui-5.36.0/swagger-ui.css` | `7eb9f5a125e4bc9b3f0b71869b66d1a3d7c501f972f53d44ef91c2ae6c5bda5e` |
| `redoc-2.5.4/redoc.standalone.js` | `dcaf76612bc4a3fbcc923a8966dee2f6146a5f32e5ce1b6f02dd60cbbf89500b` |

## Browser Markdown parser

Browser module from [markdown-it 15.0.2](https://github.com/markdown-it/markdown-it/tree/15.0.2), licensed under MIT.

Bundled dependencies:

- entities 8.0.0: BSD-2-Clause
- linkify-it 6.1.0: MIT
- mdurl 2.1.0: MIT
- punycode.js 2.3.1: MIT
- uc.micro 3.0.0: MIT

All copyright and license texts: [LICENSE-markdown-it.txt](LICENSE-markdown-it.txt).

## API reference pages

`/docs` uses [Swagger UI 5.36.0](https://github.com/swagger-api/swagger-ui/tree/v5.36.0), licensed under Apache-2.0. Both files come from the npm package [`swagger-ui-dist` 5.36.0](https://registry.npmjs.org/swagger-ui-dist/-/swagger-ui-dist-5.36.0.tgz). The registry publishes this integrity value for the archive:

```text
sha512-Lt6/Kb0gXmLdiabLhvso4VdJP9V7qJWB0zh0gzeXUV3+CMOTzMmvpJRSXN7EAjfwixwmoi9ezDbLHiexC7lA9A==
```

[swagger-ui-5.36.0/LICENSE](swagger-ui-5.36.0/LICENSE) and [NOTICE](swagger-ui-5.36.0/NOTICE) are the package's own. [swagger-ui-bundle.js.LICENSE.txt](swagger-ui-5.36.0/swagger-ui-bundle.js.LICENSE.txt) holds the notices that the upstream build collected from the libraries inside the bundle: MIT, BSD-3-Clause (ieee754) and Apache-2.0 or MPL-2.0 (DOMPurify 3.4.17).

`/redoc` uses [ReDoc 2.5.4](https://github.com/Redocly/redoc/tree/7a9ec49624529bd882eba29847343f2f916d923a), licensed under MIT. The file comes from the npm package [`redoc` 2.5.4](https://registry.npmjs.org/redoc/-/redoc-2.5.4.tgz), `bundles/redoc.standalone.js`. The registry publishes this integrity value for the archive:

```text
sha512-M6jWhG1qoBnH6TFmzJnstyCZ87HmOY/UzDm78mHiYihEdlV/YcS9ogOo1NlElnJMeLsyxHFe2yFc4sNjHTrABQ==
```

[redoc-2.5.4/LICENSE](redoc-2.5.4/LICENSE) is the package's own. [redoc.standalone.js.LICENSE.txt](redoc-2.5.4/redoc.standalone.js.LICENSE.txt) and [d87bcbdbea8f8f5aa26f.worker.js.LICENSE.txt](redoc-2.5.4/d87bcbdbea8f8f5aa26f.worker.js.LICENSE.txt) hold the notices that the upstream build collected for the bundle and for the search worker inside it: MIT and Apache-2.0 or MPL-2.0 (DOMPurify 3.4.13).

ReDoc 3 is not used because its standalone bundle is more than twice the size. The 2.5.4 bundle always requests a Redocly logo from `cdn.redoc.ly`; the page's Content-Security-Policy blocks that request, so the logo is left out.

## Updating

Download the archive from the npm registry and compare it with the registry's `dist.integrity` value before unpacking it. Copy the files unchanged into a directory named for the new version, with the package's license and notice files. Then update the table above, the same paths and hashes in `scripts/check_packages.py` and `scripts/check_installed.py`, `license-files` in `packages/server/pyproject.toml`, the paths in `static/api-docs.html` and `static/api-redoc.html`, and both copies of `THIRD_PARTY_NOTICES.md`.

A new ReDoc bundle can add different style blocks, which only a browser reports. Run `tests/e2e/test_api_reference.py` as described in the repository's `docs/testing.md` and update the two style hashes in `app.py` if it reports a blocked style.
