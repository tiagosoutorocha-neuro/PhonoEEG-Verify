# Release review

The distribution is version 0.3.0. The archived audit core stays at 0.2.0 to preserve the exact software hashes associated with the original external experiment. The command phono-review provides the new report interface.

## Source and attribution

The repository contains derived statistics, event coordinates, recording IDs used in public releases, software, synthetic audit outputs and checksums. It excludes signal recordings, archives, subject audio/video, credentials and environments. The public MSEEG index is derived from version 1, DOI 10.5281/zenodo.10797879, under CC BY 4.0. It adds identifiers, timing offsets and hashes. See the [other dataset providers](validation.md#sources-and-terms). Respect their terms, including the academic non-profit limitation on Kara One data. The MIT license is for original software. It does not extend to third-party datasets.

## Before public release

1. Review the software attribution in CITATION.cff and LICENSE and obtain agreement from all contributors. Check permissions for derived data. Confirm the manuscript author list, declarations and target journal.
2. Inspect git status and the files proposed for commit. Avoid copying a working analysis folder into this release. Use the clean distribution directory.
3. Run the offline checks and notebooks in the README. For the frozen Linux benchmark, numerical differences in timings are expected on another machine.
4. Publish the main branch to the intended repository. Confirm that the Windows and Linux CI jobs pass. Then create a tagged release and archive that release if desired. Add its actual archive identifier to the citation metadata when assigned.
5. Recheck all external source links and the manuscript declarations before submitting. The historical pilot comparison is optional and needs its original archive.
