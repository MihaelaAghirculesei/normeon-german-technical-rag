import { DatePipe } from '@angular/common';
import { Component, inject } from '@angular/core';

import type { DocumentSummary } from '../api/api-types';
import { documentsResource } from '../api/documents';
import { AuthService } from '../core/auth';
import { Notice } from '../shared/notice';
import { PageHeader } from '../shared/page-header';
import { StatusBadge } from '../shared/status-badge';
import { UploadPanel } from './upload-panel';
import { ingestionErrorMessage } from './upload-queue';

/** The chunking strategy whose chunks differ most from the PDF text layer. */
interface ExtractionWarning {
  strategy: string;
  missing: number;
  added: number;
  missingExamples: string;
  addedExamples: string;
}

const EXAMPLES = 5;

@Component({
  selector: 'app-documents-page',
  imports: [DatePipe, Notice, PageHeader, StatusBadge, UploadPanel],
  templateUrl: './documents-page.html',
  styleUrl: './documents-page.css',
})
export class DocumentsPage {
  protected readonly auth = inject(AuthService);
  protected readonly documents = documentsResource();

  protected readonly failure = ingestionErrorMessage;

  /** Set when the extraction check flagged the document, else null. */
  protected extractionWarning(doc: DocumentSummary): ExtractionWarning | null {
    const check = doc.extraction_check;
    if (!check?.incomplete) {
      return null;
    }
    const [strategy, worst] = Object.entries(check.strategies)
      .sort(([a], [b]) => a.localeCompare(b))
      .reduce((most, entry) =>
        entry[1].missing_count + entry[1].added_count > most[1].missing_count + most[1].added_count
          ? entry
          : most,
      );
    return {
      strategy,
      missing: worst.missing_count,
      added: worst.added_count,
      missingExamples: worst.missing.slice(0, EXAMPLES).join(', '),
      addedExamples: worst.added.slice(0, EXAMPLES).join(', '),
    };
  }

  /** Chunk counts per strategy, in a stable order for the table. */
  protected chunkCounts(doc: DocumentSummary): { strategy: string; count: number }[] {
    return Object.entries(doc.chunk_counts)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([strategy, count]) => ({ strategy, count }));
  }
}
