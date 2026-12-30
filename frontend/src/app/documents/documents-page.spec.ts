import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';

import type { DocumentSummary } from '../api/api-types';
import { AuthService } from '../core/auth';
import { ANNA, signedIn, signedOut } from '../core/testing';
import { DocumentsPage } from './documents-page';

const LASTENHEFT: DocumentSummary = {
  document_id: '11111111-1111-1111-1111-111111111111',
  filename: 'Lastenheft-EPS-v2.0.docx',
  doc_type: 'lastenheft',
  version_label: 'v2.0',
  valid_from: '2026-01-01',
  valid_until: null,
  page_count: null,
  status: 'ready',
  error_code: null,
  created_at: '2026-09-15T10:00:00',
  chunk_counts: { structural: 6, fixed_500: 5 },
  extraction_check: null,
};

describe('DocumentsPage', () => {
  let http: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [DocumentsPage],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    http.verify();
    signedOut();
  });

  async function render(respond: (url: string) => void) {
    const fixture = TestBed.createComponent(DocumentsPage);
    // Not whenStable() yet: the app only becomes stable once the request
    // in flight is answered, which is what respond() does.
    TestBed.tick();
    respond('/api/v1/documents');
    await fixture.whenStable();
    return fixture.nativeElement as HTMLElement;
  }

  it('lists the tenant documents from the backend', async () => {
    const el = await render((url) => http.expectOne(url).flush([LASTENHEFT]));

    const cells = [...el.querySelectorAll('tbody td')].map((td) => td.textContent?.trim());
    expect(cells[0]).toBe('Lastenheft-EPS-v2.0.docx');
    expect(cells[2]).toBe('v2.0');
    expect(cells[3]).toContain('01.01.2026');
    expect(cells[3]).toContain('heute');
    const chunkLines = [...el.querySelectorAll('td.chunks > span')].map((s) =>
      s.textContent?.replace(/\s+/g, ' ').trim(),
    );
    expect(chunkLines).toEqual(['fixed_500 5', 'structural 6']);
    expect(cells[6]).toBe('Bereit');
  });

  it('says why a document failed', async () => {
    const failed = { ...LASTENHEFT, status: 'failed', error_code: 'parse_timeout' };
    const el = await render((url) => http.expectOne(url).flush([failed]));

    expect(el.querySelector('.failure')?.textContent).toBe(
      'Das Lesen des Dokuments hat zu lange gedauert.',
    );
  });

  it('warns when the extraction lost or made up numbers', async () => {
    const strategy = (missing: string[], added: string[]) => ({
      missing_count: missing.length,
      added_count: added.length,
      missing,
      added,
    });
    const flagged: DocumentSummary = {
      ...LASTENHEFT,
      filename: 'StVZO.pdf',
      extraction_check: {
        reference_numbers: 3346,
        unchecked_pages: [],
        incomplete: true,
        strategies: {
          fixed_500: strategy(['0,57'], []),
          structural: strategy(['0,57', '0,59', '0,61', '0,66', '0,73', '0,77'], ['0,730,66']),
        },
      },
    };
    const el = await render((url) => http.expectOne(url).flush([flagged]));

    const warning = el.querySelector('details.extraction');
    expect(warning?.querySelector('summary')?.textContent).toBe('Extraktion unvollständig');
    const lines = [...(warning?.querySelectorAll('p') ?? [])].map((p) =>
      p.textContent?.replace(/\s+/g, ' ').trim(),
    );
    expect(lines).toEqual([
      '6 Zahlen aus dem PDF fehlen in den Chunks, 1 stehen nur in den Chunks (structural).',
      'Fehlt: 0,57, 0,59, 0,61, 0,66, 0,73',
      'Nur in Chunks: 0,730,66',
    ]);
  });

  it('shows no warning for a complete or unchecked extraction', async () => {
    const complete: DocumentSummary = {
      ...LASTENHEFT,
      filename: 'FZV.pdf',
      extraction_check: {
        reference_numbers: 331,
        unchecked_pages: [],
        incomplete: false,
        strategies: {
          structural: { missing_count: 0, added_count: 0, missing: [], added: [] },
        },
      },
    };
    const el = await render((url) => http.expectOne(url).flush([complete, LASTENHEFT]));

    expect(el.querySelector('details.extraction')).toBeNull();
  });

  it('offers no upload to a reader', async () => {
    TestBed.inject(AuthService).logout();
    signedIn({ ...ANNA, role: 'reader' });
    TestBed.resetTestingModule();
    TestBed.configureTestingModule({
      imports: [DocumentsPage],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);

    const el = await render((url) => http.expectOne(url).flush([]));

    expect(el.querySelector('app-upload-panel')).toBeNull();
    expect(el.textContent).toContain('Nur Administratoren');
  });

  it('says so when there are no documents', async () => {
    const el = await render((url) => http.expectOne(url).flush([]));

    expect(el.textContent).toContain('Noch keine Dokumente vorhanden.');
    expect(el.querySelector('table')).toBeNull();
  });

  it('shows an error when the backend is unreachable', async () => {
    const el = await render((url) =>
      http.expectOne(url).flush(null, { status: 502, statusText: 'Bad Gateway' }),
    );

    expect(el.querySelector('[role=alert]')?.textContent).toContain('nicht geladen');
  });
});
