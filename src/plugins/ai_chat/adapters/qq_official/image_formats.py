"""QQ outbound format policy and native file type mapping."""

IMAGE_MIMES = frozenset({'image/png', 'image/jpeg', 'image/gif'})
ALL_ARTIFACT_MIMES = IMAGE_MIMES | {'application/pdf', 'application/zip'}


def file_type_for_mime(mime):
    return 1 if mime.startswith('image/') else 4
